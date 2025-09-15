import os
from typing import List, Dict, Any
from langchain.schema import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from .llm_client import LLMClient, LLMProvider

class GroqLLMClient(LLMClient):
    """LLM client for Groq."""
    
    def __init__(self, provider: LLMProvider, model: str, temperature: float, max_tokens: int, model_kwargs: Dict[str, Any]):
        """Initialize the Groq LLM client."""
        super().__init__(provider, model, temperature, max_tokens, model_kwargs)
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        
        self.llm = ChatGroq(
            model_name=model,
            temperature=temperature,
            max_tokens=max_tokens,
            groq_api_key=self.groq_api_key,
            **{k: v for k, v in model_kwargs.items() if k not in ['api_key']}
        )
    
    async def generate(self, messages: List[Dict[str, str]]) -> Any:
        """
        Generate a response using the Groq LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content' keys
            
        Returns:
            The generated response from the LLM
        """
        # Convert messages to LangChain message format
        lc_messages = []
        for msg in messages:
            if msg["role"] == "system":
                lc_messages.append(SystemMessage(content=msg["content"]))
            else:
                lc_messages.append(HumanMessage(content=msg["content"]))
        
        return await self.llm.agenerate([lc_messages])
