import streamlit as st
from typing import Dict, Any, Optional

def display_result(result: Dict[str, Any]) -> None:
    """
    Display the evaluation result in a user-friendly format.
    
    Args:
        result: Dictionary containing the evaluation results
    """
    if not result:
        st.warning("No evaluation results to display.")
        return
    
    if not result.get("success", True):
        error_msg = result.get("error", "Unknown error occurred")
        st.error(f"❌ Evaluation failed: {error_msg}")
        return
    
    # Create a container for the result
    with st.container():
        st.subheader("📊 Evaluation Result")
        
        # Create columns for layout with adjusted spacing
        col1, col2 = st.columns([1, 3], gap="large")
        
        with col1:
            # Create a container for the verdict to control its width
            verdict_container = st.container()
            with verdict_container:
                # Display verdict with appropriate color
                verdict = result.get("verdict", "Unknown").replace("_", " ").capitalize()
                confidence = float(result.get("confidence", 0.0))
                
                # Determine color based on verdict
                if any(word in verdict.lower() for word in ["pass", "excellent", "good"]):
                    color = "#2ecc71"  # Green
                elif any(word in verdict.lower() for word in ["fail", "poor", "error"]):
                    color = "#e74c3c"  # Red
                else:
                    color = "#f39c12"  # Orange
                
                # Display verdict with color and prevent text wrapping
                st.markdown(
                    f"""
                    <div style='margin-bottom: 1.5rem;'>
                        <h3 style='color:{color}; white-space: nowrap; overflow: visible; margin-bottom: 0.5rem;'>
                            {verdict}
                        </h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Display confidence as a progress bar
                st.metric("Confidence", f"{confidence*100:.1f}%")
                st.progress(
                    min(1.0, max(0.0, float(confidence))),
                    text=f"Confidence: {confidence*100:.1f}%"
                )
        
        with col2:
            # Add some top margin to align with the verdict
            st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
            
            # Display explanation with proper spacing
            explanation = result.get("explanation", "No explanation provided.")
            st.markdown("### 📝 Explanation")
            st.markdown(f"""
            <div style='
                background-color: #f0f2f6;
                border-left: 4px solid #3498db;
                padding: 1rem;
                margin: 0.5rem 0;
                border-radius: 4px;
                color: #1a1a1a;
                line-height: 1.6;
                font-size: 1rem;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            '>
                {explanation}
            </div>
            """, unsafe_allow_html=True)
        
        # Display raw result in an expander for debugging
        with st.expander("🔍 View Raw Result"):
            st.json(result)

def display_evaluation_metrics(metrics: Dict[str, Any]) -> None:
    """
    Display evaluation metrics in a user-friendly format.
    
    Args:
        metrics: Dictionary containing evaluation metrics
    """
    if not metrics:
        return
    
    st.subheader("📈 Evaluation Metrics")
    
    # Define the order and labels for the metrics
    metric_order = [
        ("llm_provider", "LLM Provider"),
        ("model", "Model"),
        ("evaluation_mode", "Evaluation Mode"),
        ("temperature", "Temperature"),
        ("max_tokens", "Max Tokens"),
        ("top_p", "Top-p"),
        ("frequency_penalty", "Frequency Penalty"),
        ("presence_penalty", "Presence Penalty")
    ]
    
    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        # Display basic model info
        st.markdown("### Model Configuration")
        for key, label in metric_order[:3]:
            if key in metrics:
                # Format the value
                value = metrics[key]
                if key == "evaluation_mode":
                    value = value.capitalize()
                elif key == "llm_provider":
                    value = value.upper()
                elif key == "model":
                    # Ensure we're showing the exact model name from metrics
                    value = str(metrics["model"])
                
                st.markdown(f"**{label}**  {value}")
    
    with col2:
        # Display generation parameters
        st.markdown("### Generation Parameters")
        for key, label in metric_order[3:]:
            if key in metrics:
                # Format the value
                value = metrics[key]
                if isinstance(value, float):
                    display_value = f"{value:.2f}"
                else:
                    display_value = str(value)
                
                st.markdown(f"**{label}**  {display_value}")
    
    # Add a small note about the parameters
    st.caption("These are the parameters used for the evaluation.")
