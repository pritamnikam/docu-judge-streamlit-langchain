from typing import Dict, Any, Optional, List
import os
from .llm_client import LLMClient, LLMProvider
from .openai_client import OpenAILLMClient
from .groq_client import GroqLLMClient
from .bedrock_client import BedrockLLMClient
from .prompt_manager import PromptManager, EvaluationMode

class LLMService:
    """Main service for handling document evaluation using LLMs."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LLMService, cls).__new__(cls)
            cls._instance.llm_client = None
            cls._instance.prompt_manager = None
            cls._instance.current_config = {
                "provider": LLMProvider.OPENAI,
                "model": "gpt-4",
                "temperature": 0.7,
                "max_tokens": 2000,
                "top_p": 0.9,
                "top_k": 50,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "evaluation_mode": EvaluationMode.DIRECT,
                "model_kwargs": {}
            }
        return cls._instance
    
    def __init__(self):
        if not hasattr(self, 'initialized'):
            self._initialize_services()
            self.initialized = True
    
    def _initialize_services(self):
        """Initialize the LLM client and prompt manager."""
        self.llm_client = self._initialize_llm_client()
        self.prompt_manager = PromptManager(
            self.current_config.get("evaluation_mode", EvaluationMode.DIRECT)
        )
    
    def _initialize_llm_client(self) -> LLMClient:
        """Initialize the LLM client with the current configuration."""
        provider = self.current_config["provider"]
        model = self.current_config["model"]
        temperature = self.current_config["temperature"]
        max_tokens = self.current_config["max_tokens"]
        model_kwargs = self._get_model_kwargs()
        
        if provider == LLMProvider.OPENAI:
            return OpenAILLMClient(provider, model, temperature, max_tokens, model_kwargs)
        elif provider == LLMProvider.GROQ:
            return GroqLLMClient(provider, model, temperature, max_tokens, model_kwargs)
        elif provider == LLMProvider.BEDROCK:
            return BedrockLLMClient(provider, model, temperature, max_tokens, model_kwargs)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")
    
    def _get_model_kwargs(self) -> Dict[str, Any]:
        """Get model-specific keyword arguments based on the provider."""
        provider = self.current_config["provider"]
        model_kwargs = {}
        
        if provider == LLMProvider.GROQ:
            model_kwargs = {
                "top_p": self.current_config["top_p"],
                "top_k": self.current_config["top_k"],
                "frequency_penalty": self.current_config["frequency_penalty"],
                "presence_penalty": self.current_config["presence_penalty"],
                "api_key": os.getenv("GROQ_API_KEY")
            }
        elif provider == LLMProvider.OPENAI:
            model_kwargs = {
                "top_p": self.current_config["top_p"],
                "frequency_penalty": self.current_config["frequency_penalty"],
                "presence_penalty": self.current_config["presence_penalty"],
                "api_key": os.getenv("OPENAI_API_KEY")
            }
        elif provider == LLMProvider.BEDROCK:
            model_kwargs = {
                "top_p": self.current_config["top_p"],
                "top_k": self.current_config["top_k"],
                "stop_sequences": ["\n\nHuman:"]
            }
            
        return {k: v for k, v in model_kwargs.items() if v is not None}
    
    def update_llm(self, **kwargs) -> None:
        """
        Update the LLM configuration and reinitialize if needed.
        
        Args:
            **kwargs: Configuration parameters to update
        """
        config_changed = False
        
        for key, value in kwargs.items():
            if key in self.current_config and self.current_config[key] != value:
                self.current_config[key] = value
                config_changed = True
        
        if config_changed:
            self._initialize_services()
    
    async def evaluate_document(self, document: str, golden_standard: Optional[str] = None) -> Dict[str, Any]:
        """
        Evaluate a document using the configured LLM.
        
        Args:
            document: The document content to evaluate
            golden_standard: Optional golden standard content (required in comparison mode)
            
        Returns:
            Dict containing the evaluation results
        """
        evaluation_mode = self.current_config.get("evaluation_mode", EvaluationMode.DIRECT)
        
        if evaluation_mode == EvaluationMode.COMPARISON and not golden_standard:
            raise ValueError("Golden standard is required in comparison mode")
        
        system_prompt = self.prompt_manager.get_system_prompt()
        human_prompt = self.prompt_manager.get_human_prompt(
            document, 
            golden_standard if evaluation_mode == EvaluationMode.COMPARISON else None
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": human_prompt}
        ]
        
        try:
            response = await self.llm_client.generate(messages)
            result = self._parse_response(response.generations[0][0].text)
            return {"success": True, **result}
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "verdict": "Error",
                "confidence": 0.0,
                "explanation": f"An error occurred during evaluation: {str(e)}"
            }
    
    @staticmethod
    def _parse_response(response_text: str) -> Dict[str, Any]:
        """
        Parse the LLM response into a structured format.
        
        Args:
            response_text: Raw response text from the LLM
            
        Returns:
            Dict containing parsed verdict, confidence, and explanation
        """
        result = {
            "verdict": "",
            "confidence": 0.0,
            "explanation": ""
        }
        
        try:
            lines = [line.strip() for line in response_text.split('\n') if line.strip()]
            
            for line in lines:
                if line.lower().startswith("verdict:"):
                    result["verdict"] = line.split(":", 1)[1].strip()
                elif line.lower().startswith("confidence:"):
                    try:
                        result["confidence"] = float(line.split(":", 1)[1].strip())
                    except (ValueError, IndexError):
                        pass
                elif line.lower().startswith("explanation:"):
                    result["explanation"] = line.split(":", 1)[1].strip()
            
            return result
            
        except Exception as e:
            return {
                "verdict": "Error",
                "confidence": 0.0,
                "explanation": f"Failed to parse LLM response: {str(e)}"
            }

# Global instance
llm_service = LLMService()
