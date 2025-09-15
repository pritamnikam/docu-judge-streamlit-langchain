import os
import logging
from typing import Dict, Any, Optional, Type, Union

from .base import BaseLLMClient
from .openai_client import OpenAIClient
from .groq_client import GroqClient
from .bedrock_client import BedrockClient

logger = logging.getLogger(__name__)

# Map of provider names to their respective client classes
PROVIDER_MAP = {
    "openai": OpenAIClient,
    "groq": GroqClient,
    "bedrock": BedrockClient,
}

class LLMClientFactory:
    """Factory for creating LLM clients based on provider."""
    
    @staticmethod
    def get_available_providers() -> list:
        """
        Get a list of available LLM providers.
        
        Returns:
            List of available provider names
        """
        return list(PROVIDER_MAP.keys())
    
    @staticmethod
    def get_client_class(provider: str) -> Type[BaseLLMClient]:
        """
        Get the client class for a specific provider.
        
        Args:
            provider: The provider name (e.g., 'openai', 'groq', 'bedrock')
            
        Returns:
            The client class for the specified provider
            
        Raises:
            ValueError: If the provider is not supported
        """
        provider = provider.lower()
        if provider not in PROVIDER_MAP:
            raise ValueError(f"Unsupported provider: {provider}. Available providers: {', '.join(PROVIDER_MAP.keys())}")
        return PROVIDER_MAP[provider]
    
    @staticmethod
    def create_client(
        provider: str,
        model: str,
        **kwargs
    ) -> BaseLLMClient:
        """
        Create a new LLM client instance.
        
        Args:
            provider: The provider name (e.g., 'openai', 'groq', 'bedrock')
            model: The model to use
            **kwargs: Additional arguments to pass to the client constructor
            
        Returns:
            An instance of the requested LLM client
            
        Raises:
            ValueError: If the provider is not supported or required environment variables are missing
        """
        provider = provider.lower()
        
        # Check if provider is supported
        if provider not in PROVIDER_MAP:
            raise ValueError(f"Unsupported provider: {provider}. Available providers: {', '.join(PROVIDER_MAP.keys())}")
        
        # Check for required environment variables
        if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable is required for OpenAI provider")
        
        if provider == "groq" and not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY environment variable is required for Groq provider")
        
        if provider == "bedrock" and not all([
            os.getenv("AWS_ACCESS_KEY_ID"),
            os.getenv("AWS_SECRET_ACCESS_KEY"),
            os.getenv("AWS_DEFAULT_REGION")
        ]):
            raise ValueError(
                "AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_DEFAULT_REGION "
                "environment variables are required for AWS Bedrock provider"
            )
        
        # Create and return the client
        client_class = PROVIDER_MAP[provider]
        return client_class(
            model=model,
            **kwargs
        )


def get_llm_client(
    provider: str,
    model: str,
    **kwargs
) -> BaseLLMClient:
    """
    Get an LLM client instance.
    
    This is a convenience function that uses the LLMClientFactory under the hood.
    
    Args:
        provider: The provider name (e.g., 'openai', 'groq', 'bedrock')
        model: The model to use
        **kwargs: Additional arguments to pass to the client constructor
        
    Returns:
        An instance of the requested LLM client
    """
    return LLMClientFactory.create_client(provider, model, **kwargs)
