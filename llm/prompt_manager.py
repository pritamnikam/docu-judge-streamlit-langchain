from typing import Optional
from enum import Enum

class EvaluationMode(str, Enum):
    """Evaluation modes for document evaluation."""
    COMPARISON = "comparison"
    DIRECT = "direct"

class PromptManager:
    """Handles generation of prompts for different evaluation modes."""
    
    def __init__(self, evaluation_mode: EvaluationMode = EvaluationMode.DIRECT):
        """Initialize the PromptManager with the specified evaluation mode."""
        self.evaluation_mode = evaluation_mode
    
    def get_system_prompt(self) -> str:
        """Get the system prompt based on the current evaluation mode."""
        if self.evaluation_mode == EvaluationMode.COMPARISON:
            return (
                "You are a judge and your task is to evaluate documents based on the provided golden standard. "
                "Analyze the content thoroughly and provide a verdict with confidence score."
            )
        return (
            "You are a document evaluator. Analyze the provided document and provide "
            "an evaluation based on general quality, coherence, and completeness."
        )
    
    def get_human_prompt(self, document: str, golden_standard: Optional[str] = None) -> str:
        """
        Generate the human prompt based on the evaluation mode.
        
        Args:
            document: The document content to evaluate
            golden_standard: Golden standard content (required in comparison mode)
            
        Returns:
            Formatted prompt string
            
        Raises:
            ValueError: If golden_standard is required but not provided
        """
        if self.evaluation_mode == EvaluationMode.COMPARISON:
            if not golden_standard:
                raise ValueError("Golden standard is required in comparison mode")
            return self._get_comparison_prompt(document, golden_standard)
        return self._get_direct_prompt(document)
    
    def _get_comparison_prompt(self, document: str, golden_standard: str) -> str:
        """Generate prompt for comparison evaluation mode."""
        return f"""GOLDEN STANDARD:
        {golden_standard}
        
        DOCUMENT TO EVALUATE:
        {document}
        
        Please provide:
        1. A verdict (Pass/Fail) based on the document's alignment with the golden standard
        2. A confidence score between 0 and 1 (1 being most confident)
        3. A brief explanation for your verdict
        
        Format your response as:
        Verdict: [Pass/Fail]
        Confidence: [0.0-1.0]
        Explanation: [Your explanation here]"""
    
    def _get_direct_prompt(self, document: str) -> str:
        """Generate prompt for direct evaluation mode."""
        return f"""DOCUMENT TO EVALUATE:
        {document}
        
        Please provide:
        1. A quality assessment (Excellent/Good/Fair/Poor)
        2. A confidence score between 0 and 1 (1 being most confident)
        3. A brief explanation for your assessment
        
        Format your response as:
        Verdict: [Excellent/Good/Fair/Poor]
        Confidence: [0.0-1.0]
        Explanation: [Your explanation here]"""
