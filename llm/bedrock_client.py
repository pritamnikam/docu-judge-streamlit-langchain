import os
import boto3
from typing import List, Dict, Any
from langchain.schema import HumanMessage, SystemMessage
from langchain_community.chat_models import BedrockChat

from .llm_client import LLMClient, LLMProvider

class BedrockLLMClient(LLMClient):
    """LLM client for AWS Bedrock."""
    
    def __init__(self, provider: LLMProvider, model: str, temperature: float, max_tokens: int, model_kwargs: Dict[str, Any]):
        """Initialize the Bedrock LLM client."""
        super().__init__(provider, model, temperature, max_tokens, model_kwargs)
        
        # Initialize Bedrock client
        self.bedrock_runtime = boto3.client(
            service_name="bedrock-runtime",
            region_name=os.getenv("AWS_DEFAULT_REGION", "us-west-2"),
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
        )
        
        # Initialize LangChain Bedrock chat model
        self.llm = BedrockChat(
            model_id=model,
            client=self.bedrock_runtime,
            model_kwargs=model_kwargs
        )
    
    async def generate(self, messages: List[Dict[str, str]]) -> Any:
        """
        Generate a response using the Bedrock LLM.
        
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
