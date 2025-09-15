from typing import Dict, Any, List
from abc import ABC, abstractmethod
from enum import Enum

class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    GROQ = "groq"
    BEDROCK = "bedrock"

class LLMClient(ABC):
    """Base class for LLM clients."""
    
    def __init__(self, provider: LLMProvider, model: str, temperature: float, max_tokens: int, model_kwargs: Dict[str, Any]):
        """Initialize the LLM client with the specified provider, model, and configuration."""
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model_kwargs = model_kwargs
    
    @abstractmethod
    async def generate(self, messages: List[Dict[str, str]]) -> Any:
        """
        Generate a response using the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content' keys
            
        Returns:
            The generated response from the LLM
        """
        pass
