import os
import json
import logging
import boto3
from typing import Dict, Any, Optional, List

from .base import BaseLLMClient, EvaluationResult

logger = logging.getLogger(__name__)

class BedrockClient(BaseLLMClient):
    """Client for interacting with AWS Bedrock's API."""
    
    def __init__(self, **kwargs):
        """
        Initialize the Bedrock client.
        
        Args:
            **kwargs: Additional arguments to pass to the client
        """
        super().__init__(**kwargs)
        
        # Initialize the Bedrock runtime client
        self.region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
        self.client = boto3.client(
            'bedrock-runtime',
            region_name=self.region,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            aws_session_token=os.getenv("AWS_SESSION_TOKEN")
        )
    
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
            # Prepare the request body based on the model
            if "anthropic.claude" in self.model:
                body = json.dumps({
                    "prompt": f"\n\nHuman: {prompt}\n\nAssistant:",
                    "max_tokens_to_sample": kwargs.get("max_tokens", self.max_tokens),
                    "temperature": kwargs.get("temperature", self.temperature),
                    "top_p": kwargs.get("top_p", self.top_p),
                    "stop_sequences": ["\n\nHuman:"]
                })
            elif "amazon.titan" in self.model:
                body = json.dumps({
                    "inputText": prompt,
                    "textGenerationConfig": {
                        "maxTokenCount": kwargs.get("max_tokens", self.max_tokens),
                        "temperature": kwargs.get("temperature", self.temperature),
                        "topP": kwargs.get("top_p", self.top_p)
                    }
                })
            else:
                # Default to Anthropic format for other models
                body = json.dumps({
                    "prompt": f"\n\nHuman: {prompt}\n\nAssistant:",
                    "max_tokens_to_sample": kwargs.get("max_tokens", self.max_tokens),
                    "temperature": kwargs.get("temperature", self.temperature),
                })
            
            # Invoke the model
            response = self.client.invoke_model(
                body=body,
                modelId=self.model,
                accept='application/json',
                contentType='application/json'
            )
            
            # Parse the response based on the model
            response_body = json.loads(response['body'].read())
            
            if "anthropic.claude" in self.model:
                return response_body.get("completion", "").strip()
            elif "amazon.titan" in self.model:
                return response_body.get("results", [{}])[0].get("outputText", "").strip()
            else:
                # Default to Anthropic response format
                return response_body.get("completion", "").strip()
            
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
        Evaluate a document using AWS Bedrock.
        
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
                        "provider": "bedrock",
                        "model": self.model,
                        "evaluation_mode": evaluation_mode,
                    }
                )
            except json.JSONDecodeError:
                # If JSON parsing fails, try to extract information from text
                return self._parse_text_response(response, evaluation_mode)
                
        except Exception as e:
            logger.exception("Error evaluating document with AWS Bedrock")
            return EvaluationResult(
                success=False,
                error=str(e),
                verdict="Error",
                explanation=f"An error occurred during evaluation: {str(e)}",
                metrics={
                    "provider": "bedrock",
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
                "provider": "bedrock",
                "model": self.model,
                "evaluation_mode": evaluation_mode,
                "parse_warning": "Response was not valid JSON, used heuristics to parse"
            }
        )
