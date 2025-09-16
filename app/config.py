import os
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any, Union
from pydantic import Field, validator, HttpUrl, PostgresDsn, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    GROQ = "groq"
    BEDROCK = "bedrock"

class EvaluationMode(str, Enum):
    """Supported evaluation modes."""
    DIRECT = "direct"
    COMPARISON = "comparison"

class Settings(BaseSettings):
    """Application settings."""
    
    # Pydantic v2 config
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"  # Ignore extra fields in .env
    )
    
    # Application settings
    APP_NAME: str = "LLM Judge"
    DEBUG: bool = False
    LOG_LEVEL: str = "DEBUG"
    
    # File upload settings
    UPLOAD_FOLDER: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
        "uploads"
    )
    MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS: set = {".txt", ".md", ".pdf", ".docx"}
    
    # LLM settings
    LLM_PROVIDER: LLMProvider = LLMProvider.OPENAI
    LLM_MODEL: str = "gpt-4-turbo-preview"  # Default model that can be overridden by provider-specific settings
    LLM_TEMPERATURE: float = 0.7
    
    # OpenAI settings
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4-turbo-preview"
    
    # Groq settings
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL: str = "mixtral-8x7b-32768"
    
    # AWS Bedrock settings
    AWS_ACCESS_KEY_ID: Optional[str] = None
    AWS_SECRET_ACCESS_KEY: Optional[str] = None
    AWS_DEFAULT_REGION: str = "us-east-1"
    BEDROCK_MODEL: str = "anthropic.claude-v2"
    
    # Model generation settings
    TEMPERATURE: float = 0.7
    MAX_TOKENS: int = 2048
    TOP_P: float = 1.0
    FREQUENCY_PENALTY: float = 0.0
    PRESENCE_PENALTY: float = 0.0
    
    # Evaluation settings
    EVALUATION_MODE: EvaluationMode = EvaluationMode.DIRECT
    
    # UI settings
    PAGE_TITLE: str = "LLM Judge - Document Evaluation"
    PAGE_ICON: str = "📝"
    LAYOUT: str = "centered"
    
    @validator("UPLOAD_FOLDER")
    def create_upload_folder(cls, v: str) -> str:
        """Create upload folder if it doesn't exist."""
        path = Path(v)
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
        return str(path.absolute())
    
    @validator("LLM_PROVIDER", pre=True)
    def validate_llm_provider(cls, v: Union[str, LLMProvider]) -> str:
        """Validate LLM provider."""
        if isinstance(v, LLMProvider):
            return v
            
        v = v.lower() if v else ""
        if v not in [e.value for e in LLMProvider]:
            raise ValueError(f"Invalid LLM provider: {v}")
        return v
    
    @validator("EVALUATION_MODE", pre=True)
    def validate_evaluation_mode(cls, v: Union[str, EvaluationMode]) -> str:
        """Validate evaluation mode."""
        if isinstance(v, EvaluationMode):
            return v
            
        v = v.lower() if v else ""
        if v not in [e.value for e in EvaluationMode]:
            raise ValueError(f"Invalid evaluation mode: {v}")
        return v
    
    def get_llm_config(self) -> dict:
        """Get the LLM configuration based on the selected provider."""
        provider = self.LLM_PROVIDER.lower()
        
        if provider == LLMProvider.OPENAI.value:
            return {
                "api_key": self.OPENAI_API_KEY,
                "model": self.OPENAI_MODEL,
                "temperature": self.TEMPERATURE,
                "max_tokens": self.MAX_TOKENS,
            }
        elif provider == LLMProvider.GROQ.value:
            return {
                "api_key": self.GROQ_API_KEY,
                "model": self.GROQ_MODEL,
                "temperature": self.TEMPERATURE,
                "max_tokens": self.MAX_TOKENS,
            }
        elif provider == LLMProvider.BEDROCK.value:
            return {
                "aws_access_key_id": self.AWS_ACCESS_KEY_ID,
                "aws_secret_access_key": self.AWS_SECRET_ACCESS_KEY,
                "region_name": self.AWS_DEFAULT_REGION,
                "model": self.BEDROCK_MODEL,
                "temperature": self.TEMPERATURE,
                "max_tokens": self.MAX_TOKENS,
            }
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

# Create settings instance
settings = Settings()

# Export settings as a module-level variable
__all__ = ["settings"]
