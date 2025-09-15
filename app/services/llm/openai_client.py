import os
import json
import logging
from typing import Dict, Any, Optional, List

import openai
from openai import AsyncOpenAI

from .base import BaseLLMClient, EvaluationResult

logger = logging.getLogger(__name__)

class OpenAIClient(BaseLLMClient):
    """Client for interacting with OpenAI's API."""
    
    def __init__(self, **kwargs):
        """
        Initialize the OpenAI client.
        
        Args:
            **kwargs: Additional arguments to pass to the client
        """
        super().__init__(**kwargs)
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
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
        Evaluate a document using OpenAI's API.
        
        Args:
            document: The document to evaluate
            golden_standard: Optional golden standard for comparison
            evaluation_mode: Either 'direct' or 'comparison'
            **kwargs: Additional parameters for the evaluation
            
        Returns:
            EvaluationResult containing the evaluation results
        """
        try:
            # Prepare the prompt based on evaluation mode
            if evaluation_mode == "comparison" and golden_standard:
                prompt = self._create_comparison_prompt(document, golden_standard)
            else:
                prompt = self._create_direct_prompt(document)
            
            # Generate the evaluation
            response = await self.generate(prompt, **kwargs)
            
            # Parse the response
            try:
                # Try to parse as JSON
                result = json.loads(response)
                return EvaluationResult(
                    verdict=result.get("verdict", "unknown"),
                    confidence=float(result.get("confidence", 0.0)),
                    explanation=result.get("explanation", "No explanation provided"),
                    metrics={
                        "provider": "openai",
                        "model": self.model,
                        "evaluation_mode": evaluation_mode,
                    }
                )
            except json.JSONDecodeError:
                # If JSON parsing fails, try to extract information from text
                return self._parse_text_response(response, evaluation_mode)
                
        except Exception as e:
            logger.exception("Error evaluating document with OpenAI")
            return EvaluationResult(
                success=False,
                error=str(e),
                verdict="Error",
                explanation=f"An error occurred during evaluation: {str(e)}",
                metrics={
                    "provider": "openai",
                    "model": self.model,
                    "evaluation_mode": evaluation_mode,
                }
            )
    
    def _create_direct_prompt(self, document: str) -> str:
        """Create a prompt for direct document evaluation."""
        return f"""
        You are an expert document evaluator. Please evaluate the following document 
        and provide a verdict, confidence score, and detailed explanation.
        
        Document:
        {document}
        
        Please provide your evaluation in the following JSON format:
        {{
            "verdict": "pass/fail/needs_improvement",
            "confidence": 0.0-1.0,
            "explanation": "Detailed explanation of your evaluation"
        }}
        """
    
    def _create_comparison_prompt(self, document: str, golden_standard: str) -> str:
        """Create a prompt for document comparison."""
        return f"""
        You are an expert document evaluator. Please compare the following document 
        with the provided golden standard and provide a verdict, confidence score, 
        and detailed explanation of the comparison.
        
        Document to evaluate:
        {document}
        
        Golden Standard:
        {golden_standard}
        
        Please provide your evaluation in the following JSON format:
        {{
            "verdict": "pass/fail/needs_improvement",
            "confidence": 0.0-1.0,
            "explanation": "Detailed explanation of your evaluation"
        }}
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
                "provider": "openai",
                "model": self.model,
                "evaluation_mode": evaluation_mode,
                "parse_warning": "Response was not valid JSON, used heuristics to parse"
            }
        )
