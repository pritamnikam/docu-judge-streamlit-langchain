import os
import sys
import logging
import asyncio
from pathlib import Path
from typing import Optional, Dict, Any

import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx

from app.config import settings
from app.services.evaluation import evaluate_document, get_evaluation_metrics
from app.ui.components.sidebar import display_sidebar
from app.ui.components.results import display_result, display_evaluation_metrics

# Configure logging
logging.basicConfig(
    level=settings.LOG_LEVEL,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)]
)
logger = logging.getLogger(__name__)

# Set page config
st.set_page_config(
    page_title=settings.PAGE_TITLE,
    page_icon=settings.PAGE_ICON,
    layout=settings.LAYOUT
)

# Initialize session state
if 'evaluation_result' not in st.session_state:
    st.session_state.evaluation_result = None
if 'evaluation_metrics' not in st.session_state:
    st.session_state.evaluation_metrics = {}
if 'uploaded_file' not in st.session_state:
    st.session_state.uploaded_file = None
if 'golden_standard_file' not in st.session_state:
    st.session_state.golden_standard_file = None
if 'document_text' not in st.session_state:
    st.session_state.document_text = None
if 'golden_standard_text' not in st.session_state:
    st.session_state.golden_standard_text = None
if 'last_evaluation' not in st.session_state:
    st.session_state.last_evaluation = None

# Helper function to read uploaded file
def read_uploaded_file(uploaded_file) -> str:
    """Read content from an uploaded file."""
    try:
        # For text files
        if uploaded_file.type.startswith('text/'):
            return uploaded_file.read().decode('utf-8')
        # For PDFs
        elif uploaded_file.type == 'application/pdf':
            try:
                import PyPDF2
                from io import BytesIO
                
                pdf_reader = PyPDF2.PdfReader(BytesIO(uploaded_file.getvalue()))
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text.strip()
            except ImportError:
                logger.warning("PyPDF2 not installed. Install with: pip install PyPDF2")
        # For Word documents
        elif uploaded_file.type in ['application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                                  'application/msword']:
            try:
                from docx import Document
                from io import BytesIO
                
                doc = Document(BytesIO(uploaded_file.getvalue()))
                return "\n".join([para.text for para in doc.paragraphs])
            except ImportError:
                logger.warning("python-docx not installed. Install with: pip install python-docx")
        
        # If we get here, either the file type isn't supported or required libraries aren't installed
        file_ext = Path(uploaded_file.name).suffix.lower()
        supported_formats = {
            '.txt': 'text/plain',
            '.md': 'text/markdown',
            '.pdf': 'application/pdf',
            '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            '.doc': 'application/msword'
        }
        
        # Read as plain text as a fallback
        try:
            return uploaded_file.read().decode('utf-8', errors='replace')
        except:
            pass
            
        return f"[Error: Could not process {uploaded_file.name}. " \
               f"Supported formats: {', '.join(supported_formats.keys())}. " \
               f"Required packages: PyPDF2 for PDFs, python-docx for Word documents]"
    except Exception as e:
        logger.error(f"Error reading file {uploaded_file.name}: {e}", exc_info=True)
        raise Exception(f"Could not read file {uploaded_file.name}: {e}")

# Main app
def main():
    """Main application function."""
    st.title("📝 LLM Judge - Document Evaluation")
    st.write("Evaluate documents using various LLM providers")
    
    # Sidebar
    with st.sidebar:
        sidebar_data = display_sidebar()
    
    # Main content area
    st.header("📄 Document Evaluation")
    
    # Document upload section
    uploaded_file = st.file_uploader(
        "Upload Document",
        type=settings.ALLOWED_EXTENSIONS,
        key="document_uploader"
    )
    
    if uploaded_file is not None:
        st.session_state.uploaded_file = uploaded_file
        try:
            document_text = read_uploaded_file(uploaded_file)
            st.session_state.document_text = document_text
            st.success(f"Successfully loaded {uploaded_file.name}")
        except Exception as e:
            st.error(f"Error loading file: {e}")
    
    # Display golden standard upload if in comparison mode
    if sidebar_data["evaluation_mode"] == "comparison":
        st.subheader("Golden Standard")
        golden_standard_file = st.file_uploader(
            "Upload Golden Standard",
            type=settings.ALLOWED_EXTENSIONS,
            key="golden_standard_uploader"
        )
        
        if golden_standard_file is not None:
            st.session_state.golden_standard_file = golden_standard_file
            try:
                golden_standard_text = read_uploaded_file(golden_standard_file)
                st.session_state.golden_standard_text = golden_standard_text
                st.success(f"Successfully loaded golden standard: {golden_standard_file.name}")
            except Exception as e:
                st.error(f"Error loading golden standard file: {e}")
    
    # Add some spacing
    st.markdown("---")
    
    # Evaluation button
    if st.button("🚀 Evaluate Document", use_container_width=True):
        if not st.session_state.get("document_text"):
            st.error("Please upload a document to evaluate")
        elif (sidebar_data["evaluation_mode"] == "comparison" and 
              not st.session_state.get("golden_standard_text")):
            st.error("Please upload a golden standard document for comparison")
        else:
            with st.spinner("Evaluating document..."):
                try:
                    # Call the evaluation function
                    llm_settings = sidebar_data["llm_settings"].copy()
                    # Ensure we're using the correct model from the selected provider
                    provider = llm_settings.get('provider', settings.LLM_PROVIDER)
                    model = llm_settings.get('model', getattr(settings, f"{provider.upper()}_MODEL"))
                    llm_settings['model'] = model
                    # Remove evaluation_mode from llm_settings to prevent duplicate parameter
                    llm_settings.pop('evaluation_mode', None)
                    
                    result = asyncio.run(
                        evaluate_document(
                            document=st.session_state.document_text,
                            golden_standard=st.session_state.get("golden_standard_text"),
                            evaluation_mode=sidebar_data["evaluation_mode"],
                            **llm_settings
                        )
                    )
                    
                    # Display results
                    st.session_state.last_evaluation = result
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"An error occurred during evaluation: {str(e)}")
    
    # Display previous evaluation results if available
    if 'last_evaluation' in st.session_state:
        display_result(st.session_state.last_evaluation)
        
        # Display metrics if available
        metrics = get_evaluation_metrics()
        if metrics:
            display_evaluation_metrics(metrics)

if __name__ == "__main__":
    # Ensure the event loop is set up for async operations
    if not hasattr(st.session_state, '_loop'):
        st.session_state._loop = asyncio.new_event_loop()
    asyncio.set_event_loop(st.session_state._loop)
    
    # Run the main function
    main()
