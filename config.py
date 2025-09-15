from enum import Enum
from pydantic import BaseModel, Field
from typing import Optional

class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    GROQ = "groq"
    BEDROCK = "bedrock"

class EvaluationMode(str, Enum):
    """Evaluation modes for document evaluation."""
    COMPARISON = "comparison"
    DIRECT = "direct"

class Config(BaseModel):
    """Configuration for the LLM Judge application."""
    # LLM Configuration
    llm_provider: LLMProvider = Field(default=LLMProvider.OPENAI, description="The LLM provider to use")
    llm_model: str = Field(default="gpt-4", description="The model to use for evaluation")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(default=2000, ge=1, description="Maximum number of tokens to generate")
    
    # Generation parameters
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, description="Nucleus sampling parameter")
    top_k: int = Field(default=50, ge=0, description="Top-k sampling parameter")
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, description="Frequency penalty")
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, description="Presence penalty")
    
    # Application settings
    evaluation_mode: EvaluationMode = Field(
        default=EvaluationMode.DIRECT, 
        description="Evaluation mode (comparison or direct)"
    )
    debug: bool = Field(default=False, description="Enable debug mode")

# Create a global config instance
config = Config()
