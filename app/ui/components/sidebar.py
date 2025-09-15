import streamlit as st
from typing import Dict, Any, Optional, Tuple
from enum import Enum
from app.config import settings, LLMProvider, EvaluationMode

def get_llm_settings() -> Dict[str, Any]:
    """
    Get the current LLM settings from the session state.
    
    Returns:
        Dictionary containing the current LLM settings
    """
    return {
        "provider": st.session_state.get("llm_provider", settings.LLM_PROVIDER),
        "model": st.session_state.get("llm_model", settings.OPENAI_MODEL),
        "temperature": st.session_state.get("temperature", settings.TEMPERATURE),
        "max_tokens": st.session_state.get("max_tokens", settings.MAX_TOKENS),
        "top_p": st.session_state.get("top_p", settings.TOP_P),
        "frequency_penalty": st.session_state.get("frequency_penalty", settings.FREQUENCY_PENALTY),
        "presence_penalty": st.session_state.get("presence_penalty", settings.PRESENCE_PENALTY),
        "evaluation_mode": st.session_state.get("evaluation_mode", settings.EVALUATION_MODE)
    }

def display_provider_settings():
    """Display LLM provider settings in the sidebar."""
    st.subheader("LLM Provider")
    
    # Provider selection
    provider = st.selectbox(
        "Select Provider",
        [p.value for p in LLMProvider],
        index=[p.value for p in LLMProvider].index(st.session_state.get("llm_provider", settings.LLM_PROVIDER.value)),
        key="llm_provider_select",
        help="Select the LLM provider to use for evaluation"
    )
    
    # Update session state
    st.session_state.llm_provider = LLMProvider(provider)
    
    # Model selection based on provider
    model_key = f"{provider}_model"
    
    # Get available models for the selected provider
    models = {
        LLMProvider.OPENAI: ["gpt-4", "gpt-4-turbo-preview", "gpt-3.5-turbo"],
        LLMProvider.GROQ: ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "whisper-large-v3"],
        LLMProvider.BEDROCK: ["anthropic.claude-v2", "anthropic.claude-instant-v1", "amazon.titan-text-express-v1"]
    }
    
    # Get current model from session state or settings
    current_model = st.session_state.get("llm_model", getattr(settings, f"{provider.upper()}_MODEL"))
    
    # Display model selection
    model = st.selectbox(
        "Model",
        models[LLMProvider(provider)],
        index=models[LLMProvider(provider)].index(current_model) if current_model in models[LLMProvider(provider)] else 0,
        key=model_key,
        help="Select the model to use for evaluation"
    )
    
    # Update session state
    st.session_state.llm_model = model
    
    return provider

def display_evaluation_settings():
    """Display evaluation settings in the sidebar."""
    st.subheader("Evaluation Settings")
    
    # Evaluation mode
    evaluation_mode = st.radio(
        "Evaluation Mode",
        [mode.value for mode in EvaluationMode],
        index=[mode.value for mode in EvaluationMode].index(
            st.session_state.get("evaluation_mode", settings.EVALUATION_MODE.value)
        ),
        format_func=lambda x: "Direct Evaluation" if x == "direct" else "Comparison with Golden Standard",
        key="evaluation_mode_radio"
    )
    
    # Update session state
    st.session_state.evaluation_mode = EvaluationMode(evaluation_mode)
    
    # Golden standard upload if in comparison mode
    golden_standard_text = None
    if evaluation_mode == "comparison":
        # Use a session state key to maintain the uploaded file
        if 'golden_standard_uploader_key' not in st.session_state:
            st.session_state.golden_standard_uploader_key = f"golden_standard_uploader_{len(st.session_state)}"
            
        golden_standard_file = st.file_uploader(
            "Upload Golden Standard",
            type=settings.ALLOWED_EXTENSIONS,
            key=st.session_state.golden_standard_uploader_key,
            help="Upload the golden standard document for comparison"
        )
        
        if golden_standard_file is not None:
            try:
                golden_standard_text = golden_standard_file.read().decode("utf-8")
                st.session_state.golden_standard_text = golden_standard_text
            except Exception as e:
                st.error(f"Error reading golden standard file: {e}")
    else:
        # Clear golden standard text when not in comparison mode
        if "golden_standard_text" in st.session_state:
            del st.session_state.golden_standard_text
    
    return evaluation_mode, st.session_state.get("golden_standard_text")

def display_advanced_settings():
    """Display advanced settings in an expander."""
    with st.expander("Advanced Settings"):
        # Temperature
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=st.session_state.get("temperature", settings.TEMPERATURE),
            step=0.1,
            help="Controls randomness in the model's responses. Lower values make the output more deterministic."
        )
        st.session_state.temperature = temperature
        
        # Max tokens
        max_tokens = st.number_input(
            "Max Tokens",
            min_value=1,
            max_value=8000,
            value=st.session_state.get("max_tokens", settings.MAX_TOKENS),
            step=100,
            help="Maximum number of tokens to generate in the response."
        )
        st.session_state.max_tokens = max_tokens
        
        # Top-p
        top_p = st.slider(
            "Top-p (nucleus sampling)",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.get("top_p", settings.TOP_P),
            step=0.05,
            help="Controls diversity via nucleus sampling. Lower values make the output more focused."
        )
        st.session_state.top_p = top_p
        
        # Frequency penalty
        frequency_penalty = st.slider(
            "Frequency Penalty",
            min_value=-2.0,
            max_value=2.0,
            value=st.session_state.get("frequency_penalty", settings.FREQUENCY_PENALTY),
            step=0.1,
            help="Positive values decrease the likelihood of repeating tokens."
        )
        st.session_state.frequency_penalty = frequency_penalty
        
        # Presence penalty
        presence_penalty = st.slider(
            "Presence Penalty",
            min_value=-2.0,
            max_value=2.0,
            value=st.session_state.get("presence_penalty", settings.PRESENCE_PENALTY),
            step=0.1,
            help="Positive values increase the likelihood of talking about new topics."
        )
        st.session_state.presence_penalty = presence_penalty
        
        return {
            "provider": st.session_state.get("llm_provider", settings.LLM_PROVIDER),
            "model": st.session_state.get("llm_model", getattr(settings, f"{st.session_state.get('llm_provider', settings.LLM_PROVIDER).name.upper()}_MODEL")),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "evaluation_mode": st.session_state.get("evaluation_mode", settings.EVALUATION_MODE)
        }

def display_sidebar():
    """Display the sidebar with all settings."""
    st.header("⚙️ Settings")
    
    # Display provider settings
    provider = display_provider_settings()
    
    # Display evaluation settings
    evaluation_mode, golden_standard_text = display_evaluation_settings()
    
    # Display advanced settings
    llm_settings = display_advanced_settings()
    
    # Add some spacing
    st.markdown("---")
    
    # Display app info
    st.markdown("### About")
    st.markdown(
        "LLM Judge is a tool for evaluating documents using various "
        "Large Language Models (LLMs)."
    )
    
    return {
        "provider": provider,
        "evaluation_mode": evaluation_mode,
        "golden_standard_text": golden_standard_text,
        "llm_settings": llm_settings
    }
