# Import all dependencies
import streamlit as st
import os
import imageio
import tensorflow as tf
import cv2
import numpy as np
from lipnet_predictor import LipNetPredictor
import tempfile
import time

# Set page config
st.set_page_config(
    page_title='LipNet - Advanced Lip Reading AI',
    page_icon='👄',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        text-align: center;
        color: #333;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        font-size: 1.5rem;
        font-weight: 600;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    }
    .info-card {
        background: linear-gradient(135deg, #e8eaf6 0%, #f3e5f5 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
        color: #1a1a1a;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .info-card strong {
        color: #667eea;
        font-weight: 700;
    }
    .model-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        margin: 0.25rem;
    }
    .badge-unseen {
        background: linear-gradient(90deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    .badge-overlapped {
        background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
        color: white;
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        width: 100%;
        font-size: 1.1rem;
    }
    .comparison-box {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 👄 LipNet Advanced AI")
    st.markdown("---")
    
    st.markdown("""
    **Two Model Architecture:**
    
    **🔴 Unseen Speaker Model**
    - Trained on speakers not in test set
    - Better generalization
    - 178 epochs training
    
    **🔵 Overlapped Speaker Model**
    - Trained on same speakers in test
    - Higher accuracy on known speakers
    - 368 epochs training
    """)
    
    st.markdown("---")
    
    model_type = st.radio(
        "Select Model Type:",
        ["🔴 Unseen Speakers", "🔵 Overlapped Speakers", "⚡ Both Models (Compare)"],
        help="Choose which model to use for prediction"
    )
    
    mode = st.radio(
        "Select Mode:",
        ["📤 Upload Video", "📁 Sample Videos"],
        help="Upload your own video or use samples"
    )
    
    st.markdown("---")
    st.markdown("**Supported:** .mpg, .mp4, .avi")
    st.markdown("**Optimal:** 3 seconds, frontal lip view")

# Header
st.markdown('<h1 class="main-header">👄 LipNet - Advanced Lip Reading</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Professional lip reading with dual-model architecture</p>', unsafe_allow_html=True)

# Model selection info
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if "Both" in model_type:
        st.markdown("""
        <div style='text-align: center;'>
            <span class="model-badge badge-unseen">Unseen Speaker Model</span>
            <span class="model-badge badge-overlapped">Overlapped Speaker Model</span>
        </div>
        """, unsafe_allow_html=True)
    elif "Unseen" in model_type:
        st.markdown("""
        <div style='text-align: center;'>
            <span class="model-badge badge-unseen">Unseen Speaker Model Active</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='text-align: center;'>
            <span class="model-badge badge-overlapped">Overlapped Speaker Model Active</span>
        </div>
        """, unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_predictor(model_type):
    with st.spinner(f'🔄 Loading {model_type} model...'):
        predictor = LipNetPredictor(model_type=model_type, face_predictor_path=None)
        return predictor

def process_video(video_path, model_type_selection):
    """Process video with selected model(s)"""
    results = {}
    
    if "Both" in model_type_selection:
        # Use both models
        try:
            predictor_unseen = load_predictor('unseen')
            text_unseen, mouth_frames_unseen = predictor_unseen.predict_video(video_path)
            results['unseen'] = {'text': text_unseen, 'frames': mouth_frames_unseen}
        except Exception as e:
            st.error(f"Unseen model error: {str(e)}")
            results['unseen'] = {'text': '', 'frames': None}
        
        try:
            predictor_overlapped = load_predictor('overlapped')
            text_overlapped, mouth_frames_overlapped = predictor_overlapped.predict_video(video_path)
            results['overlapped'] = {'text': text_overlapped, 'frames': mouth_frames_overlapped}
        except Exception as e:
            st.error(f"Overlapped model error: {str(e)}")
            results['overlapped'] = {'text': '', 'frames': None}
            
    elif "Unseen" in model_type_selection:
        try:
            predictor = load_predictor('unseen')
            text, mouth_frames = predictor.predict_video(video_path)
            results['unseen'] = {'text': text, 'frames': mouth_frames}
        except Exception as e:
            st.error(f"Error: {str(e)}")
            results['unseen'] = {'text': '', 'frames': None}
    else:
        try:
            predictor = load_predictor('overlapped')
            text, mouth_frames = predictor.predict_video(video_path)
            results['overlapped'] = {'text': text, 'frames': mouth_frames}
        except Exception as e:
            st.error(f"Error: {str(e)}")
            results['overlapped'] = {'text': '', 'frames': None}
    
    return results

# Main content
if mode == "📤 Upload Video":
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<p style="text-align: center; color: #667eea; font-weight: 600; font-size: 1.1rem;">📤 Upload your video</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("", type=['mpg', 'mp4', 'avi'], label_visibility="collapsed")
    
    if uploaded_file is not None:
        st.markdown("---")
        
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎥 Original Video")
            st.video(uploaded_file)
            
            st.markdown("### 📊 Video Information")
            cap = cv2.VideoCapture(tmp_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            cap.release()
            
            st.markdown(f"""
            <div class="info-card">
                <strong>Frames:</strong> {frame_count}<br>
                <strong>FPS:</strong> {fps:.2f}<br>
                <strong>Duration:</strong> {duration:.2f}s
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 🤖 AI Processing")
            
            with st.spinner('🔍 Analyzing video with LipNet...'):
                try:
                    results = process_video(tmp_path, model_type)
                    
                    # Display results
                    if "Both" in model_type:
                        # Show comparison
                        st.markdown("### 🎯 Model Comparison")
                        
                        col_a, col_b = st.columns(2)
                        
                        with col_a:
                            st.markdown("**🔴 Unseen Speaker Model**")
                            if results.get('unseen'):
                                st.markdown(f"""
                                <div class="comparison-box">
                                    <strong>Prediction:</strong><br>
                                    "{results['unseen']['text']}"
                                </div>
                                """, unsafe_allow_html=True)
                        
                        with col_b:
                            st.markdown("**🔵 Overlapped Speaker Model**")
                            if results.get('overlapped'):
                                st.markdown(f"""
                                <div class="comparison-box">
                                    <strong>Prediction:</strong><br>
                                    "{results['overlapped']['text']}"
                                </div>
                                """, unsafe_allow_html=True)
                        
                        # Show mouth frames from first model
                        if results.get('unseen') and results['unseen']['frames'] is not None:
                            imageio.mimsave('mouth_animation.gif', 
                                          results['unseen']['frames'][:75], fps=10)
                            st.image('mouth_animation.gif', 
                                   caption='Processed mouth region (75 frames)')
                    
                    else:
                        # Single model result
                        model_key = 'unseen' if 'Unseen' in model_type else 'overlapped'
                        
                        if results.get(model_key):
                            st.markdown(f"""
                            <div class="prediction-box">
                                💬 "{results[model_key]['text']}"
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Show mouth animation
                            if results[model_key]['frames'] is not None:
                                imageio.mimsave('mouth_animation.gif',
                                              results[model_key]['frames'][:75], fps=10)
                                st.image('mouth_animation.gif',
                                       caption='Processed mouth region (75 frames)')
                            
                            st.success("✅ Lip reading completed!")
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.info("💡 Ensure video shows clear frontal lip movements")
                
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

else:  # Sample Videos Mode
    st.markdown("---")
    st.info("⚠️ Sample videos mode: Please implement video selection from LipNet/evaluation/samples/GRID folder")
    
# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p><strong>LipNet Architecture:</strong> 3D CNN + Bidirectional GRU + CTC Decoding</p>
    <p>🚀 Two specialized models: Unseen speakers (178 epochs) & Overlapped speakers (368 epochs)</p>
    <p>Built with TensorFlow, Keras & Streamlit</p>
</div>
""", unsafe_allow_html=True)
