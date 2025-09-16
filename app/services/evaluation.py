import asyncio
import logging
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field

from app.config import settings
from app.services.llm import get_llm_client, BaseLLMClient

logger = logging.getLogger(__name__)

class EvaluationResult(BaseModel):
    """Model for evaluation results."""
    success: bool = True
    verdict: str = "Unknown"
    confidence: float = 0.0
    explanation: str = ""
    metrics: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    
    def dict(self, *args, **kwargs):
        # Override dict to exclude None values
        return {k: v for k, v in super().dict(*args, **kwargs).items() if v is not None}

class EvaluationService:
    """Service for evaluating documents using LLMs."""
    
    def __init__(self):
        self.llm_client: Optional[BaseLLMClient] = None
    
    def _initialize_client(self):
        """Initialize the LLM client with current settings."""
        try:
            self.llm_client = get_llm_client(
                provider=settings.LLM_PROVIDER,
                model=getattr(settings, f"{settings.LLM_PROVIDER.upper()}_MODEL"),
                temperature=settings.TEMPERATURE,
                max_tokens=settings.MAX_TOKENS,
                top_p=settings.TOP_P,
                frequency_penalty=settings.FREQUENCY_PENALTY,
                presence_penalty=settings.PRESENCE_PENALTY
            )
        except Exception as e:
            logger.error(f"Failed to initialize LLM client: {e}")
            raise
    
    async def evaluate_document(
        self,
        document: str,
        golden_standard: Optional[str] = None,
        evaluation_mode: Optional[str] = None,
        **llm_settings
    ) -> EvaluationResult:
        """
        Evaluate a document using the configured LLM.
        
        Args:
            document: The document to evaluate
            golden_standard: Optional golden standard for comparison
            evaluation_mode: Either 'direct' or 'comparison'
            **llm_settings: Additional LLM settings (model, temperature, etc.)
            
        Returns:
            EvaluationResult containing the evaluation results
        """
        if not document or not document.strip():
            return EvaluationResult(
                success=False,
                error="Document is empty",
                verdict="Error",
                explanation="The provided document is empty."
            )
        
        try:
            # Get the model from llm_settings or fall back to settings
            provider = llm_settings.get('provider', settings.LLM_PROVIDER)
            model = llm_settings.get('model') or getattr(settings, f"{provider.upper()}_MODEL")
            
            # Update client with current settings
            self.llm_client = get_llm_client(
                provider=provider,
                model=model,
                temperature=llm_settings.get('temperature', settings.TEMPERATURE),
                max_tokens=llm_settings.get('max_tokens', settings.MAX_TOKENS),
                top_p=llm_settings.get('top_p', settings.TOP_P),
                frequency_penalty=llm_settings.get('frequency_penalty', settings.FREQUENCY_PENALTY),
                presence_penalty=llm_settings.get('presence_penalty', settings.PRESENCE_PENALTY)
            )
            
            # Use provided mode or default from settings
            mode = evaluation_mode or settings.EVALUATION_MODE
            
            # Prepare the prompt based on evaluation mode
            if mode == "comparison" and golden_standard:
                prompt = self._create_comparison_prompt(document, golden_standard)
            else:
                prompt = self._create_direct_prompt(document)
            
            try:
                # Call the LLM
                response = await self.llm_client.generate(prompt)
                
                # Parse the response
                result = self._parse_evaluation_response(response)
                
                # Add metrics
                result.metrics.update({
                    "evaluation_mode": mode,
                    "llm_provider": llm_settings.get('provider', settings.LLM_PROVIDER),
                    "model": llm_settings.get('model', getattr(settings, f"{settings.LLM_PROVIDER.upper()}_MODEL")),
                    "temperature": float(llm_settings.get('temperature', settings.TEMPERATURE)),
                    "max_tokens": int(llm_settings.get('max_tokens', settings.MAX_TOKENS)),
                    "top_p": float(llm_settings.get('top_p', settings.TOP_P)),
                    "frequency_penalty": float(llm_settings.get('frequency_penalty', settings.FREQUENCY_PENALTY)),
                    "presence_penalty": float(llm_settings.get('presence_penalty', settings.PRESENCE_PENALTY))
                })
                
                return result
                
            except Exception as e:
                logger.exception("Error during document evaluation")
                return EvaluationResult(
                    success=False,
                    error=str(e),
                    verdict="Error",
                    explanation=f"An error occurred during evaluation: {str(e)}"
                )
        
        except Exception as e:
            logger.error(f"Error during document evaluation: {e}")
            return EvaluationResult(
                success=False,
                error="Failed to evaluate document",
                verdict="Error",
                explanation=f"An error occurred during evaluation: {str(e)}"
            )
    
    def _create_direct_prompt(self, document: str) -> str:
        """Create a prompt for direct document evaluation."""
        return f"""
        You are an expert document evaluator. Please evaluate the following document 
        and provide a detailed assessment including a verdict, confidence score, 
        and a clear explanation of your evaluation.
        
        Document to evaluate:
        {document}
        
        Please provide your evaluation in the following JSON format:
        {{
            "verdict": "pass/fail/needs_improvement",
            "confidence": 0.0-1.0,
            "explanation": "A detailed explanation of your evaluation. For 'fail' or 'needs_improvement' verdicts, please include specific issues found and suggestions for improvement."
        }}
        
        Important guidelines:
        - Be specific and detailed in your explanation
        - For 'fail' verdicts, list all issues found
        - For 'needs_improvement', provide clear suggestions
        - Maintain a professional and constructive tone
        """
    
    def _create_comparison_prompt(self, document: str, golden_standard: str) -> str:
        """Create a prompt for document comparison."""
        return f"""
        You are an expert document evaluator. Please compare the following document 
        with the provided golden standard and provide a comprehensive evaluation.
        
        --- DOCUMENT TO EVALUATE ---
        {document}
        ----------------------------
        
        --- GOLDEN STANDARD CONTENT ---
        {golden_standard}
        --------------------------------
        
        Please provide your evaluation in the following JSON format:
        {{
            "verdict": "pass/fail/needs_improvement",
            "confidence": 0.0-1.0,
            "explanation": "A detailed comparison of the document against the golden standard. Highlight specific matches, discrepancies, and areas needing improvement. For 'fail' or 'needs_improvement' verdicts, provide specific examples from both documents."
        }}
        
        Evaluation criteria:
        1. Content accuracy and completeness
        2. Adherence to the golden standard format and structure
        3. Clarity and coherence
        4. Any missing or incorrect information
        
        Important notes:
        - The content above is the actual text to be evaluated, not a file path
        - Focus on comparing the content of both documents
        - Be specific in your analysis and provide actionable feedback
        - If the document is empty or cannot be evaluated, provide a clear explanation
        """
    
    def _parse_evaluation_response(self, response: str) -> EvaluationResult:
        """
        Parse the LLM response into an EvaluationResult.
        
        Args:
            response: Raw response from the LLM
            
        Returns:
            Parsed EvaluationResult
        """
        try:
            # Try to parse as JSON
            import json
            data = json.loads(response.strip())
            
            return EvaluationResult(
                verdict=data.get("verdict", "unknown"),
                confidence=float(data.get("confidence", 0.0)),
                explanation=data.get("explanation", "No explanation provided"),
            )
            
        except json.JSONDecodeError:
            # If JSON parsing fails, try to extract information from text
            return self._parse_text_response(response)
        except Exception as e:
            logger.error(f"Error parsing evaluation response: {e}")
            return EvaluationResult(
                success=False,
                error="Failed to parse evaluation response",
                verdict="Error",
                explanation=f"The evaluation response could not be parsed: {str(e)}"
            )
    
    def _parse_text_response(self, text: str) -> EvaluationResult:
        """Parse a text response when JSON parsing fails."""
        # Clean up the text
        text = text.strip()
        
        # Default values
        verdict = "unknown"
        confidence = 0.5
        explanation = "No detailed explanation provided"
        
        # Try to extract structured information
        import re
        
        # Look for verdict indicators
        text_lower = text.lower()
        if any(word in text_lower for word in ["pass", "good", "excellent", "satisfactory"]):
            verdict = "pass"
        elif any(word in text_lower for word in ["fail", "poor", "inadequate", "unsatisfactory"]):
            verdict = "fail"
        elif any(word in text_lower for word in ["improve", "partial", "needs work"]):
            verdict = "needs_improvement"
        
        # Try to extract confidence (look for percentages or 0-1 numbers)
        percent_match = re.search(r'(?:confidence|score)[: ]*([0-9.]+)%', text_lower)
        if not percent_match:
            percent_match = re.search(r'\b(\d+)%', text)
        if percent_match:
            confidence = float(percent_match.group(1)) / 100.0
        else:
            float_match = re.search(r'(?:confidence|score)[: ]*(0\.\d+|1\.0)', text_lower)
            if not float_match:
                float_match = re.search(r'\b(0\.\d+|1\.0)\b', text)
            if float_match:
                confidence = float(float_match.group(1))
        
        # Try to extract explanation
        explanation_sections = [
            # Look for sections that might contain explanations
            r'explanation[:\s]*(.*?)(?=\n\w+:|\Z)',
            r'reason[:\s]*(.*?)(?=\n\w+:|\Z)',
            r'analysis[:\s]*(.*?)(?=\n\w+:|\Z)',
            r'(?<!\w)(?:because|since|as)[^\n]+',
        ]
        
        for pattern in explanation_sections:
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                explanation = match.group(1).strip() if match.lastindex else match.group(0).strip()
                # Clean up the explanation
                explanation = re.sub(r'^[\s\-*:]+', '', explanation)  # Remove leading bullets, dashes, colons
                explanation = re.sub(r'\s+', ' ', explanation).strip()  # Normalize whitespace
                if explanation:
                    break
        
        # If no explanation was found with patterns, use the first few sentences
        if explanation == "No detailed explanation provided" and len(text) > 0:
            # Take first 2-3 sentences as explanation
            sentences = re.split(r'(?<=[.!?])\s+', text)
            if len(sentences) > 2:
                explanation = ' '.join(sentences[:3])
            else:
                explanation = text[:300]  # First 300 chars if we can't split sentences
        
        return EvaluationResult(
            verdict=verdict,
            confidence=min(1.0, max(0.0, confidence)),  # Ensure confidence is between 0 and 1
            explanation=explanation or "No explanation provided"
        )

# Global instance
_evaluation_service = None

def get_evaluation_service() -> EvaluationService:
    """Get the global evaluation service instance."""
    global _evaluation_service
    if _evaluation_service is None:
        _evaluation_service = EvaluationService()
    return _evaluation_service

# Async wrapper functions for Streamlit compatibility
async def evaluate_document(
    document: str, 
    golden_standard: Optional[str] = None, 
    evaluation_mode: Optional[str] = None,
    **llm_settings
) -> Dict[str, Any]:
    """
    Evaluate a document using the evaluation service.
    
    Args:
        document: The document to evaluate
        golden_standard: Optional golden standard for comparison
        evaluation_mode: Either 'direct' or 'comparison'
        **llm_settings: Additional LLM settings (model, temperature, etc.)
        
    Returns:
        Dictionary with evaluation results
    """
    service = get_evaluation_service()
    result = await service.evaluate_document(document, golden_standard, evaluation_mode, **llm_settings)
    return result.dict()

def get_evaluation_metrics() -> Dict[str, Any]:
    """
    Get the latest evaluation metrics.
    
    Returns:
        Dictionary containing evaluation metrics
    """
    if not _evaluation_service or not _evaluation_service.llm_client:
        return {}
    
    # Get the actual values from the LLM client
    client = _evaluation_service.llm_client
    return {
        "llm_provider": getattr(client, 'provider', settings.LLM_PROVIDER),
        "model": getattr(client, 'model', getattr(settings, f"{settings.LLM_PROVIDER.upper()}_MODEL")),
        "evaluation_mode": getattr(_evaluation_service, 'evaluation_mode', settings.EVALUATION_MODE),
        "temperature": getattr(client, 'temperature', settings.TEMPERATURE),
        "max_tokens": getattr(client, 'max_tokens', settings.MAX_TOKENS),
        "top_p": getattr(client, 'top_p', settings.TOP_P),
        "frequency_penalty": getattr(client, 'frequency_penalty', settings.FREQUENCY_PENALTY),
        "presence_penalty": getattr(client, 'presence_penalty', settings.PRESENCE_PENALTY)
    }
