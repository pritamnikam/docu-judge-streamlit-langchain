from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Union
from enum import Enum
from pydantic import BaseModel, Field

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

class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""
    
    def __init__(
        self,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        **kwargs
    ):
        """
        Initialize the LLM client.
        
        Args:
            model: The model to use
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum number of tokens to generate
            top_p: Nucleus sampling parameter (0-1)
            frequency_penalty: Penalty for token frequency (-2 to 2)
            presence_penalty: Penalty for new tokens (-2 to 2)
            **kwargs: Additional provider-specific parameters
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.kwargs = kwargs
    
    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate a response to the given prompt.
        
        Args:
            prompt: The prompt to generate a response for
            **kwargs: Additional parameters for the generation
            
        Returns:
            The generated text
        """
        pass
    
    @abstractmethod
    async def evaluate_document(
        self,
        document: str,
        golden_standard: Optional[str] = None,
        evaluation_mode: str = "direct",
        **kwargs
    ) -> EvaluationResult:
        """
        Evaluate a document using the LLM.
        
        Args:
            document: The document to evaluate
            golden_standard: Optional golden standard for comparison
            evaluation_mode: Either 'direct' or 'comparison'
            **kwargs: Additional parameters for the evaluation
            
        Returns:
            EvaluationResult containing the evaluation results
        """
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            "provider": self.__class__.__name__,
            "model_name": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            **self.kwargs
        }
    
    def _create_direct_prompt(self, document: str) -> str:
        """Create a prompt for direct document evaluation."""
        return f"""
        You are an expert document evaluator. Your task is to evaluate the following document content 
        (provided directly below, not as a file reference):
        
        --- BEGIN DOCUMENT CONTENT ---
        {document}
        --- END DOCUMENT CONTENT ---
        
        Please provide your evaluation in the following JSON format:
        {{
            "verdict": "pass/fail/needs_improvement",
            "confidence": 0.0-1.0,
            "explanation": "Your detailed evaluation here..."
        }}
        
        Important instructions:
        1. The content above is the complete document to evaluate - it is not a file path or reference
        2. If the content appears to be truncated, evaluate what is provided
        3. For 'fail' or 'needs_improvement' verdicts, be specific about the issues found
        4. Provide actionable suggestions for improvement when appropriate
        """
    
    def _create_comparison_prompt(self, document: str, golden_standard: str) -> str:
        """Create a prompt for document comparison."""
        return f"""
        You are an expert document evaluator. Your task is to compare the following two documents:
        
        1. DOCUMENT TO EVALUATE (provided directly below):
        --- BEGIN DOCUMENT ---
        {document}
        --- END DOCUMENT ---
        
        2. GOLDEN STANDARD (provided directly below):
        --- BEGIN GOLDEN STANDARD ---
        {golden_standard}
        --- END GOLDEN STANDARD ---
        
        Please provide your evaluation in the following JSON format:
        {{
            "verdict": "pass/fail/needs_improvement",
            "confidence": 0.0-1.0,
            "explanation": "Your detailed comparison here..."
        }}
        
        Important instructions:
        1. Both documents are provided in full above - they are not file references
        2. Focus on comparing the actual content of both documents
        3. Be specific about any differences, missing information, or areas needing improvement
        4. Provide actionable feedback for any issues found
        5. If a document appears incomplete, evaluate what is available
        """
