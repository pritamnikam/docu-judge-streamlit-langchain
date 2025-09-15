import os
from typing import List, Dict, Any, Optional
from langchain.schema import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .llm_client import LLMClient, LLMProvider

class OpenAILLMClient(LLMClient):
    """LLM client for OpenAI."""
    
    def __init__(self, provider: LLMProvider, model: str, temperature: float, max_tokens: int, model_kwargs: Dict[str, Any]):
        """Initialize the OpenAI LLM client."""
        super().__init__(provider, model, temperature, max_tokens, model_kwargs)
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            frequency_penalty=model_kwargs.get("frequency_penalty"),
            presence_penalty=model_kwargs.get("presence_penalty"),
            top_p=model_kwargs.get("top_p"),
            openai_api_key=self.openai_api_key
        )
    
    async def generate(self, messages: List[Dict[str, str]]) -> Any:
        """
        Generate a response using the OpenAI LLM.
        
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
