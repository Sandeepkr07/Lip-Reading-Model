# Import all of the dependencies
import streamlit as st
import os 
import imageio 
import tensorflow as tf 
import cv2
from utils import load_video_from_path, num_to_char
from modelutil import load_model
import tempfile
import time

# Set the layout to the streamlit app as wide 
st.set_page_config(
    page_title='LipSense - Lip Reading AI',
    page_icon='🎶',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Custom CSS for professional look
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
        color: #666;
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
    .stButton>button:hover {
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        transform: translateY(-2px);
        transition: all 0.3s;
    }
    .upload-text {
        text-align: center;
        color: #667eea;
        font-weight: 600;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# Setup the sidebar
with st.sidebar: 
    st.markdown("### LipSense AI")
    st.markdown("---")
    st.markdown("""
    **About LipNet**
    
    LipNet is a state-of-the-art Deep learning model for lip reading. 
    It uses a combination of:
    - 3D Convolutional Neural Networks
    - Bidirectional LSTM layers
    - CTC (Connectionist Temporal Classification)
    
    **Model Details:**
    - Trained for 96 epochs
    - Achieves high accuracy on GRID corpus
    - Processes video at 75 frames
    """)
    st.markdown("---")
    
    mode = st.radio(
        "Select Mode:",
        ["📤 Upload Video", "📁 Sample Videos"],
        help="Choose to upload your own video or use sample videos"
    )
    
    st.markdown("---")
    st.markdown("**Supported Formats:** .mpg, .mp4, .avi")
    st.markdown("**Max Video Length:** 3 seconds")

# Header
st.markdown('<h1 class="main-header">LipSense - AI Lip Reading</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload a video and let AI read the lips for you!</p>', unsafe_allow_html=True)

# Load model (cached)
@st.cache_resource
def get_model():
    with st.spinner('🔄 Loading AI model...'):
        return load_model()

model = get_model()

if mode == "📤 Upload Video":
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<p class="upload-text">📤 Upload your lip reading video</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("", type=['mpg', 'mp4', 'avi'], label_visibility="collapsed")
    
    if uploaded_file is not None:
        st.markdown("---")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mpg') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        # Generate two columns 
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
            
            with st.spinner('🔍 Extracting lip movements...'):
                try:
                    # Load and process video
                    video_frames = load_video_from_path(tmp_path)
                    
                    # Create animation
                    imageio.mimsave('animation.gif', video_frames, fps=10)
                    st.image('animation.gif', caption='Processed lip region (what the AI sees)')
                    
                    st.markdown("### 🎯 AI Prediction")
                    
                    # Make prediction
                    with st.spinner('🧠 AI is reading the lips...'):
                        progress_bar = st.progress(0)
                        for i in range(100):
                            time.sleep(0.01)
                            progress_bar.progress(i + 1)
                        
                        yhat = model.predict(tf.expand_dims(video_frames, axis=0))
                        decoder = tf.keras.backend.ctc_decode(yhat, [75], greedy=True)[0][0].numpy()
                        
                        # Convert prediction to text
                        converted_prediction = tf.strings.reduce_join(num_to_char(decoder)).numpy().decode('utf-8')
                        
                        st.markdown(f"""
                        <div class="prediction-box">
                            💬 "{converted_prediction}"
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.success("✅ Lip reading completed successfully!")
                        
                        with st.expander("🔍 View Raw Token Output"):
                            st.code(decoder)
                
                except Exception as e:
                    st.error(f"❌ Error processing video: {str(e)}")
                    st.info("💡 Tip: Make sure your video shows a clear frontal view of lips speaking.")
                
                finally:
                    # Cleanup
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

else:  # Sample Videos Mode
    st.markdown("---")
    
    # Check if sample videos exist
    sample_path = os.path.join('..', 'data', 's1')
    if os.path.exists(sample_path):
        options = os.listdir(sample_path)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            selected_video = st.selectbox('📁 Choose a sample video', options)
        
        if selected_video:
            st.markdown("---")
            
            # Generate two columns 
            col1, col2 = st.columns(2)
            
            with col1: 
                st.markdown("### 🎥 Original Video")
                file_path = os.path.join('..','data','s1', selected_video)
                
                # Convert to mp4
                if not os.path.exists('test_video.mp4') or st.button('🔄 Reload Video'):
                    os.system(f'ffmpeg -i {file_path} -vcodec libx264 test_video.mp4 -y')
                
                video = open('test_video.mp4', 'rb') 
                video_bytes = video.read() 
                st.video(video_bytes)
            
            with col2: 
                st.markdown("### 🤖 AI Processing")
                
                with st.spinner('🔍 Processing video...'):
                    try:
                        from utils import load_data
                        video_frames, annotations = load_data(tf.convert_to_tensor(file_path))
                        
                        imageio.mimsave('animation.gif', video_frames, fps=10)
                        st.image('animation.gif', caption='Processed lip region (what the AI sees)')
                        
                        st.markdown("### 🎯 AI Prediction")
                        
                        with st.spinner('🧠 AI is reading the lips...'):
                            yhat = model.predict(tf.expand_dims(video_frames, axis=0))
                            decoder = tf.keras.backend.ctc_decode(yhat, [75], greedy=True)[0][0].numpy()
                            converted_prediction = tf.strings.reduce_join(num_to_char(decoder)).numpy().decode('utf-8')
                            
                            # Also show ground truth
                            ground_truth = tf.strings.reduce_join(num_to_char(annotations)).numpy().decode('utf-8')
                            
                            st.markdown(f"""
                            <div class="prediction-box">
                                💬 Prediction: "{converted_prediction}"
                            </div>
                            """, unsafe_allow_html=True)
                            
                            st.markdown(f"""
                            <div class="info-card">
                                <strong>📝 Ground Truth:</strong> "{ground_truth}"
                            </div>
                            """, unsafe_allow_html=True)
                            
                            st.success("✅ Lip reading completed successfully!")
                            
                            with st.expander("🔍 View Raw Token Output"):
                                st.code(decoder)
                    
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
    else:
        st.warning("⚠️ Sample videos directory not found. Please use the 'Upload Video' mode.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>Powered by LipNet Deep Learning Model | Trained on GRID Corpus</p>
    <p>🚀 Built with ❤️ By Swarup Chanda</p>
</div>
""", unsafe_allow_html=True)
        
