import os
import json
import logging
from typing import Dict, Any, Optional, List

import groq

from .base import BaseLLMClient, EvaluationResult

logger = logging.getLogger(__name__)

class GroqClient(BaseLLMClient):
    """Client for interacting with Groq's API."""
    
    def __init__(self, **kwargs):
        """
        Initialize the Groq client.
        
        Args:
            **kwargs: Additional arguments to pass to the client
        """
        super().__init__(**kwargs)
        self.client = groq.AsyncClient(api_key=os.getenv("GROQ_API_KEY"))
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate a response to the given prompt.
        
        Args:
            prompt: The prompt to generate a response for
            **kwargs: Additional parameters for the generation
            
        Returns:
            The generated text
        """
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                top_p=kwargs.get("top_p", self.top_p),
                frequency_penalty=kwargs.get("frequency_penalty", self.frequency_penalty),
                presence_penalty=kwargs.get("presence_penalty", self.presence_penalty),
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    async def evaluate_document(
        self,
        document: str,
        golden_standard: Optional[str] = None,
        evaluation_mode: str = "direct",
        **kwargs
    ) -> EvaluationResult:
        """
        Evaluate a document using Groq's API.
        
        Args:
            document: The document to evaluate
            golden_standard: Optional golden standard for comparison
            evaluation_mode: Either 'direct' or 'comparison'
            **kwargs: Additional parameters for the evaluation
            
        Returns:
            EvaluationResult containing the evaluation results
        """
        try:
            # Log the input for debugging
            logger.debug(f"Document content (first 200 chars): {str(document)[:200]}...")
            if golden_standard:
                logger.debug(f"Golden standard content (first 200 chars): {str(golden_standard)[:200]}...")
            
            # Prepare the prompt using base class methods
            if evaluation_mode == "comparison" and golden_standard:
                prompt = self._create_comparison_prompt(document, golden_standard)
            else:
                prompt = self._create_direct_prompt(document)
                
            logger.debug(f"Generated prompt (first 300 chars): {prompt[:300]}...")
            
            # Generate the evaluation
            response = await self.generate(prompt, **kwargs)
            logger.debug(f"Raw response: {response}")
            
            # Parse the response
            try:
                # Clean the response to handle any markdown code blocks
                clean_response = response.strip()
                if '```json' in clean_response:
                    clean_response = clean_response.split('```json')[1].split('```')[0].strip()
                elif '```' in clean_response:
                    clean_response = clean_response.split('```')[1].split('```')[0].strip()
                
                # Parse the JSON response
                result = json.loads(clean_response)
                return EvaluationResult(
                    success=True,
                    verdict=result.get("verdict", "unknown").lower(),
                    confidence=float(result.get("confidence", 0.0)),
                    explanation=result.get("explanation", "No explanation provided"),
                    metrics={
                        "provider": "groq",
                        "model": self.model,
                        "evaluation_mode": evaluation_mode,
                        "temperature": self.temperature,
                        "max_tokens": self.max_tokens,
                        "top_p": self.top_p,
                        "frequency_penalty": self.frequency_penalty,
                        "presence_penalty": self.presence_penalty,
                    }
                )
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON response: {e}")
                logger.error(f"Response was: {response}")
                # If JSON parsing fails, try to extract information from text
                return self._parse_text_response(response, evaluation_mode)
                
        except Exception as e:
            logger.error(f"Error in evaluate_document: {str(e)}", exc_info=True)
            return EvaluationResult(
                success=False,
                verdict="error",
                confidence=0.0,
                explanation=f"An error occurred during evaluation: {str(e)}",
                error=str(e)
            )
    
    def _create_direct_prompt(self, document: str) -> str:
        """Create a prompt for direct document evaluation."""
        return f"""
        You are an expert document evaluator. Please evaluate the following document 
        and provide a detailed assessment including a verdict, confidence score, 
        and a clear explanation of your evaluation.
        
        IMPORTANT: The document content is provided directly below. Please do not 
        attempt to access any external files or resources.
        
        --- DOCUMENT CONTENT ---
        {document}
        -----------------------
        
        Please provide your evaluation in the following JSON format:
        {{
            "verdict": "pass/fail/needs_improvement",
            "confidence": 0.0-1.0,
            "explanation": "A detailed explanation of your evaluation. For 'fail' or 'needs_improvement' verdicts, please include specific issues found and suggestions for improvement."
        }}
        
        Important guidelines:
        - The content above is the actual text to be evaluated, not a file path
        - Be specific and detailed in your explanation
        - For 'fail' verdicts, list all issues found
        - For 'needs_improvement', provide clear suggestions
        - If the document is empty or cannot be evaluated, provide a clear explanation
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
    
    def _parse_text_response(self, text: str, evaluation_mode: str) -> EvaluationResult:
        """Parse a text response when JSON parsing fails."""
        # Simple heuristic to extract verdict and confidence
        verdict = "unknown"
        confidence = 0.5  # Default confidence
        
        text_lower = text.lower()
        
        # Try to extract verdict
        if any(word in text_lower for word in ["pass", "good", "excellent"]):
            verdict = "pass"
        elif any(word in text_lower for word in ["fail", "poor", "inadequate"]):
            verdict = "fail"
        elif any(word in text_lower for word in ["improve", "partial", "needs work"]):
            verdict = "needs_improvement"
        
        # Try to extract confidence (look for percentages or 0-1 numbers)
        import re
        percent_match = re.search(r'(\d+)%', text)
        if percent_match:
            confidence = float(percent_match.group(1)) / 100.0
        else:
            float_match = re.search(r'\b(0\.\d+)\b', text)
            if float_match:
                confidence = float(float_match.group(1))
        
        return EvaluationResult(
            verdict=verdict,
            confidence=confidence,
            explanation=text,
            metrics={
                "provider": "groq",
                "model": self.model,
                "evaluation_mode": evaluation_mode,
                "parse_warning": "Response was not valid JSON, used heuristics to parse"
            }
        )
