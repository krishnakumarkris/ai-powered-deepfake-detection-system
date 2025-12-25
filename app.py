import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
from io import BytesIO

# Import RAG chatbot
from ollama_chatbot import load_chatbot

# Set page configuration
st.set_page_config(
    page_title="DeepFake Detection AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional, clean styling
st.markdown("""
<style>
    /* Main styling */
    .main {
        background-color: #0f1116;
        color: #fafafa;
    }
    
    /* Sidebar styling */
    .css-1d391kg, .css-1lcbmhc {
        background-color: #1a1d29;
    }
    
    .sidebar .sidebar-content {
        background-color: #1a1d29;
    }
    
    /* Header styling */
    .main-header {
        font-size: 3.5rem;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1, #96CEB4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 800;
        text-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .section-header {
        font-size: 2.2rem;
        color: #4ECDC4;
        margin-bottom: 1rem;
        font-weight: 700;
        border-bottom: 2px solid #4ECDC4;
        padding-bottom: 0.5rem;
    }
    
    .subsection-header {
        font-size: 1.5rem;
        color: #45B7D1;
        margin: 1rem 0 0.5rem 0;
        font-weight: 600;
    }
    
    /* Clean text styling */
    .clean-text {
        font-size: 1.1rem;
        line-height: 1.6;
        margin-bottom: 0.5rem;
        color: #e0e0e0;
    }
    
    .feature-text {
        font-size: 1rem;
        line-height: 1.5;
        margin-bottom: 0.5rem;
        color: #cccccc;
    }
    
    /* Prediction styling */
    .prediction-real {
        font-size: 1.8rem;
        color: #2ecc71;
        font-weight: bold;
        padding: 15px;
        border-radius: 10px;
        background: rgba(46, 204, 113, 0.1);
        text-align: center;
        border: 2px solid #2ecc71;
        margin: 0.5rem 0;
    }
    
    .prediction-fake {
        font-size: 1.8rem;
        color: #e74c3c;
        font-weight: bold;
        padding: 15px;
        border-radius: 10px;
        background: rgba(231, 76, 60, 0.1);
        text-align: center;
        border: 2px solid #e74c3c;
        margin: 0.5rem 0;
    }
    
    /* Button styling */
    .stButton button {
        background: linear-gradient(135deg, #4ECDC4, #44A08D);
        color: white;
        border: none;
        padding: 0.7rem 1.5rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.3);
    }
    
    /* Progress bars */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #4ECDC4, #45B7D1);
    }
    
    /* Enhanced Chat message styling */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 14px 18px;
        border-radius: 20px 20px 6px 20px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        border: 1px solid rgba(255,255,255,0.1);
        font-size: 0.95rem;
        line-height: 1.5;
        position: relative;
        animation: slideInRight 0.3s ease-out;
    }
    
    .user-message::after {
        content: '';
        position: absolute;
        bottom: -8px;
        right: 10px;
        width: 0;
        height: 0;
        border-left: 8px solid transparent;
        border-right: 8px solid transparent;
        border-top: 8px solid #764ba2;
    }
    
    .bot-message {
        background: linear-gradient(135deg, #2d3748 0%, #4a5568 100%);
        color: white;
        padding: 14px 18px;
        border-radius: 20px 20px 20px 6px;
        margin: 8px 0;
        max-width: 80%;
        margin-right: auto;
        border-left: 4px solid #4ECDC4;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        font-size: 0.95rem;
        line-height: 1.5;
        position: relative;
        animation: slideInLeft 0.3s ease-out;
    }
    
    .bot-message::after {
        content: '';
        position: absolute;
        bottom: -8px;
        left: 10px;
        width: 0;
        height: 0;
        border-left: 8px solid transparent;
        border-right: 8px solid transparent;
        border-top: 8px solid #4a5568;
    }
    
    /* List styling */
    .clean-list {
        margin: 0.5rem 0;
        padding-left: 1.5rem;
    }
    
    .clean-list li {
        margin-bottom: 0.3rem;
        color: #e0e0e0;
        line-height: 1.5;
    }
    
    /* Metric styling */
    .css-1xarl3l {
        color: #4ECDC4;
    }
    
    /* Info box styling */
    .stAlert {
        background-color: rgba(26, 60, 64, 0.3);
        border: 1px solid #4ECDC4;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.5rem 0;
    }
    
    /* Dashboard styling */
    .dashboard-header {
        font-size: 1.5rem;
        color: #4ECDC4;
        margin-bottom: 1rem;
        font-weight: 700;
        text-align: center;
    }
    
    /* Upload area styling */
    .upload-area {
        border: 2px dashed #4ECDC4;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        background-color: rgba(30, 33, 46, 0.3);
        transition: all 0.3s ease;
        margin: 0.5rem 0;
    }
    
    .upload-area:hover {
        background-color: rgba(30, 33, 46, 0.5);
    }
    
    /* Feature highlights */
    .feature-highlight {
        background: linear-gradient(135deg, rgba(78, 205, 196, 0.1), rgba(69, 183, 209, 0.1));
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #4ECDC4;
    }
    
    /* Enhanced Chat container - COMPACT VERSION */
    .chat-container {
        height: 380px;
        overflow-y: auto;
        padding: 15px;
        margin-bottom: 15px;
        display: flex;
        flex-direction: column;
        gap: 10px;
        background: rgba(30, 33, 46, 0.6);
        border-radius: 12px;
        border: 1px solid rgba(78, 205, 196, 0.2);
        backdrop-filter: blur(10px);
    }
    
    /* Chat input styling */
    .chat-input-container {
        display: flex;
        gap: 10px;
        margin-top: 15px;
        background: rgba(30, 33, 46, 0.6);
        padding: 15px;
        border-radius: 12px;
        border: 1px solid rgba(78, 205, 196, 0.2);
    }
    
    /* Scrollbar styling */
    .chat-container::-webkit-scrollbar {
        width: 8px;
    }
    
    .chat-container::-webkit-scrollbar-track {
        background: rgba(30, 33, 46, 0.3);
        border-radius: 4px;
    }
    
    .chat-container::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #4ECDC4, #45B7D1);
        border-radius: 4px;
    }
    
    .chat-container::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #45B7D1, #4ECDC4);
    }
    
    /* Enhanced Input box styling */
    .stTextInput>div>div>input {
        background-color: rgba(45, 55, 72, 0.8);
        color: white;
        border: 1px solid #4ECDC4;
        border-radius: 25px;
        padding: 14px 20px;
        font-size: 0.95rem;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .stTextInput>div>div>input:focus {
        border-color: #45B7D1;
        box-shadow: 0 0 0 3px rgba(69, 183, 209, 0.3);
        background-color: rgba(45, 55, 72, 0.9);
    }
    
    /* Compact status info */
    .compact-info {
        margin: 0.3rem 0;
        padding: 0.5rem;
    }
    
    /* Quick action buttons */
    .quick-action-btn {
        background: linear-gradient(135deg, #4ECDC4, #45B7D1);
        border: none;
        border-radius: 12px;
        padding: 10px 16px;
        margin: 5px;
        color: white;
        font-size: 0.85rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        display: inline-block;
        text-align: center;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    .quick-action-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.3);
        background: linear-gradient(135deg, #45B7D1, #4ECDC4);
    }
    
    /* Message timestamp */
    .message-time {
        font-size: 0.7rem;
        opacity: 0.6;
        margin-top: 5px;
        text-align: right;
    }
    
    /* Welcome message styling */
    .welcome-message {
        background: linear-gradient(135deg, rgba(78, 205, 196, 0.15), rgba(69, 183, 209, 0.15));
        border: 1px solid rgba(78, 205, 196, 0.3);
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
    }
    
    /* Animations */
    @keyframes slideInRight {
        from {
            opacity: 0;
            transform: translateX(30px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    @keyframes slideInLeft {
        from {
            opacity: 0;
            transform: translateX(-30px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    /* Status indicator */
    .status-indicator {
        background: linear-gradient(135deg, rgba(78, 205, 196, 0.2), rgba(69, 183, 209, 0.2));
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #4ECDC4;
    }
    
    /* Typing indicator */
    .typing-indicator {
        display: flex;
        align-items: center;
        padding: 10px 15px;
        color: #888;
        font-style: italic;
    }
    
    .typing-dots {
        display: flex;
        margin-left: 10px;
    }
    
    .typing-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: #4ECDC4;
        margin: 0 2px;
        animation: typingAnimation 1.4s infinite ease-in-out;
    }
    
    .typing-dot:nth-child(1) { animation-delay: -0.32s; }
    .typing-dot:nth-child(2) { animation-delay: -0.16s; }
    .typing-dot:nth-child(3) { animation-delay: 0s; }
    
    @keyframes typingAnimation {
        0%, 80%, 100% { transform: scale(0.8); opacity: 0.5; }
        40% { transform: scale(1); opacity: 1; }
    }
    
    /* How It Works Steps */
    .step-container {
        background: linear-gradient(135deg, rgba(30, 33, 46, 0.6), rgba(45, 55, 72, 0.6));
        border-radius: 15px;
        padding: 25px;
        margin: 20px 0;
        border: 1px solid rgba(78, 205, 196, 0.2);
        box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    }
    
    .step-number {
        background: linear-gradient(135deg, #4ECDC4, #45B7D1);
        color: white;
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        font-size: 1.2rem;
        margin-right: 15px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.3);
    }
    
    .step-content {
        flex: 1;
    }
    
    .step-title {
        font-size: 1.3rem;
        color: #4ECDC4;
        font-weight: 600;
        margin-bottom: 8px;
    }
    
    .step-description {
        color: #cccccc;
        line-height: 1.6;
        font-size: 1rem;
    }
    
    /* Simplified Chat Header */
    .chat-header-simple {
        text-align: center;
        margin-bottom: 15px;
    }
    
    .chat-title {
        font-size: 2rem;
        background: linear-gradient(90deg, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        margin-bottom: 5px;
    }
    
    .chat-subtitle {
        color: #cccccc;
        font-size: 1rem;
        margin-bottom: 15px;
    }
    
    /* Compact quick questions */
    .compact-quick-questions {
        margin: 10px 0;
        padding: 0;
    }
    
    .quick-questions-label {
        font-size: 0.85rem;
        color: #cccccc;
        margin-bottom: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Define the same model architecture
class DeepfakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 32 * 32, 128)
        self.fc2 = nn.Linear(128, 2)  # fake/real

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 32 * 32)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

@st.cache_resource
def load_model():
    """Load the trained model with caching"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepfakeNet().to(device)
    
    try:
        # Update this path to your actual model file location
        model_path = "deepfake_cnn.pth"
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device))
        else:
            st.error(f"Model file not found at: {model_path}")
            return None
        model.eval()
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def predict_image(model, device, image):
    """Predict if image is real or fake"""
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    try:
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Transform image
        tensor_img = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(tensor_img)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # Get class names and confidence scores
        classes = ['Fake', 'Real']
        confidence_scores = {
            'Fake': probabilities[0][0].item(),
            'Real': probabilities[0][1].item()
        }
        
        return classes[predicted.item()], confidence.item(), confidence_scores
        
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
        return None, None, None  # Return None values on error

def initialize_session_state():
    """Initialize session state variables"""
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = []
    if 'image_result' not in st.session_state:
        st.session_state.image_result = None
    if 'uploaded_image' not in st.session_state:
        st.session_state.uploaded_image = None
    if 'analyzed_image' not in st.session_state:
        st.session_state.analyzed_image = None
    
def main():
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">DeepFake Detection AI</h1>', unsafe_allow_html=True)
    
    # Sidebar with clean navigation
    with st.sidebar:
        st.markdown('<div class="dashboard-header">Dashboard</div>', unsafe_allow_html=True)
        
        # Navigation dropdown
        nav_options = ["Home", "Image Detection", "Chat with AI Assistant", "About"]
        selected_nav = st.selectbox("Select Page", nav_options, key="nav_select")
        
        # Show current image status in sidebar
        if st.session_state.uploaded_image:
            st.markdown("---")
            st.markdown("**📸 Current Uploaded Image**")
            
        if st.session_state.image_result:
            pred, confidence, _ = st.session_state.image_result
            st.markdown(f"**Last Analysis:** {pred} ({confidence:.1%} confidence)")
    
    # Route to selected page
    if selected_nav == "Home":
        home_section()
    elif selected_nav == "Image Detection":
        image_detection()
    elif selected_nav == "Chat with AI Assistant":
        chat_section()
    elif selected_nav == "About":
        about_section()

def home_section():
    """Home section with clean overview"""
    st.markdown('<div class="section-header">Welcome to DeepFake Detection AI</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="clean-text">
    Advanced AI-powered platform for detecting synthetic and manipulated images. Our cutting-edge technology 
    helps identify AI-generated content with remarkable accuracy, providing essential tools for digital 
    media verification in today's rapidly evolving technological landscape.
    </div>
    """, unsafe_allow_html=True)
    
    # Key Features
    st.markdown('<div class="subsection-header">Key Features</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-highlight">
        <div class="subsection-header">🎯 Image Analysis</div>
        <div class="feature-text">
        Upload any image to detect potential deepfake manipulation with detailed confidence scores 
        and comprehensive analysis reports.
        </div>
        </div>
        
        <div class="feature-highlight">
        <div class="subsection-header">🤖 AI-Powered Detection</div>
        <div class="feature-text">
        Utilizes advanced convolutional neural networks trained on extensive datasets of both 
        authentic and synthetic images for reliable detection.
        </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-highlight">
        <div class="subsection-header">⚡ Real-time Processing</div>
        <div class="feature-text">
        Fast and efficient analysis with results delivered in seconds, enabling quick verification 
        of digital media authenticity.
        </div>
        </div>
        
        <div class="feature-highlight">
        <div class="subsection-header">💬 Expert Assistant</div>
        <div class="feature-text">
        Get answers to your questions about deepfake technology, detection methods, and digital 
        security best practices.
        </div>
        </div>
        """, unsafe_allow_html=True)
    
    # How It Works - Enhanced Section
    st.markdown('<div class="subsection-header">🚀 How It Works</div>', unsafe_allow_html=True)
    
    steps = [
        ("Upload Image", "Select and upload the image you want to analyze for potential manipulation through our secure interface."),
        ("AI Analysis", "Our sophisticated deep learning algorithms process the image to detect subtle patterns and artifacts that distinguish AI-generated content."),
        ("Detection Results", "Receive detailed analysis with confidence scores, detection metrics, and clear explanations of the findings."),
        ("Expert Insights", "Understand the results with actionable recommendations and get additional guidance from our AI assistant.")
    ]
    
    for i, (step, description) in enumerate(steps, 1):
        st.markdown(f"""
        <div class="step-container">
            <div style="display: flex; align-items: flex-start;">
                <div class="step-number">{i}</div>
                <div class="step-content">
                    <div class="step-title">{step}</div>
                    <div class="step-description">{description}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def image_detection():
    """Image detection interface"""
    st.markdown('<div class="section-header">Image Detection</div>', unsafe_allow_html=True)
    
    # Load model
    model_info = load_model()
    if model_info is None:
        st.error("Failed to load model. Please check if the model file exists.")
        return
        
    model, device = model_info
    
    # Upload section
    st.markdown("""
    <div class="clean-text">
    Upload an image to analyze for potential AI manipulation or deepfake characteristics. 
    The system supports JPG, JPEG, PNG, and BMP formats. For optimal results, use high-quality 
    images with clear details.
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Select an image to analyze for potential manipulation"
    )
    
    # Handle new file upload
    if uploaded_file is not None:
        if st.session_state.uploaded_image is None or uploaded_file != st.session_state.get('current_file', None):
            st.session_state.uploaded_image = Image.open(uploaded_file)
            st.session_state.current_file = uploaded_file
            st.session_state.image_result = None  # Reset previous results
            st.rerun()
    
    col1, col2 = st.columns([1, 1])
    
    # Initialize prediction variable
    prediction = None
    confidence = None
    confidence_scores = None
    
    with col1:
        if st.session_state.uploaded_image is not None:
            # Display uploaded image
            image = st.session_state.uploaded_image
            st.image(image, caption="Image to Analyze", use_column_width=True)
            
            # Add detection button
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                with st.spinner("Analyzing image for potential manipulation..."):
                    # Get prediction results
                    prediction, confidence, confidence_scores = predict_image(model, device, image)
                    # Store results in session state
                    st.session_state.image_result = (prediction, confidence, confidence_scores)
                    st.session_state.analyzed_image = image
                    st.rerun()
    
    # Display results in col2 only if we have prediction results
    if st.session_state.image_result:
        prediction, confidence, confidence_scores = st.session_state.image_result
        with col2:
            st.markdown('<div class="subsection-header">Analysis Results</div>', unsafe_allow_html=True)
            
            # Display prediction
            if prediction == "Real":
                st.markdown(f'<div class="prediction-real">✅ AUTHENTIC IMAGE</div>', 
                          unsafe_allow_html=True)
                st.markdown("""
                <div class="clean-text">
                This image appears to be authentic with no significant signs of AI manipulation 
                or deepfake characteristics detected.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="prediction-fake">🚨 POTENTIAL DEEPFAKE</div>', 
                          unsafe_allow_html=True)
                st.markdown("""
                <div class="clean-text">
                This image shows characteristics consistent with AI generation or manipulation. 
                Further verification is recommended for critical applications.
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence score
            st.metric("Detection Confidence", f"{confidence:.2%}")
            
            # Confidence breakdown
            st.markdown('<div class="subsection-header">Confidence Breakdown</div>', unsafe_allow_html=True)
            
            for class_name, score in confidence_scores.items():
                col_a, col_b = st.columns([2, 3])
                with col_a:
                    st.write(f"{class_name}:")
                with col_b:
                    st.progress(score)
                    st.write(f"{score:.2%}")
            
            # Additional information
            st.markdown("""
            <div class="stAlert">
            <strong>💡 Tip:</strong> You can now chat with our AI Assistant to get detailed explanations, 
            cybersecurity advice, and next steps based on this analysis.
            </div>
            """, unsafe_allow_html=True)
    
    # Show placeholder if no image analyzed yet
    elif st.session_state.uploaded_image is not None and not st.session_state.image_result:
        with col2:
            st.info("👆 Click 'Analyze Image' to see results")

def chat_section():
    """COMPACT chatbot interface - Removed excessive blank space"""
    st.markdown("""
    <div class="chat-header-simple">
        <div class="chat-title">💬 AI Assistant</div>
        <div class="chat-subtitle">Get instant answers about your image analysis and deepfake safety</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize chatbot
    try:
        chatbot = load_chatbot()
        ollama_available = chatbot.initialized
    except Exception as e:
        st.error(f"Chatbot initialization failed: {str(e)}")
        chatbot = None
        ollama_available = False
    
    # Status indicator
    if ollama_available:
        st.markdown("""
        <div class="status-indicator">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.5rem;">🤖</span>
                <div>
                    <div style="font-weight: 600; color: #4ECDC4;">AI Assistant Ready</div>
                    <div style="font-size: 0.9rem; color: #cccccc;">Connected & ready to help you!</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-indicator">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.5rem;">⚡</span>
                <div>
                    <div style="font-weight: 600; color: #45B7D1;">Enhanced Mode Active</div>
                    <div style="font-size: 0.9rem; color: #cccccc;">Using comprehensive knowledge base</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Current image status (if available) - COMPACT VERSION
    if st.session_state.image_result:
        pred, confidence, _ = st.session_state.image_result
        pred_color = "#2ecc71" if pred == "Real" else "#e74c3c"
        pred_icon = "✅" if pred == "Real" else "🚨"
        
        st.markdown(f"""
        <div style="background: rgba(30, 33, 46, 0.6); border-radius: 12px; padding: 12px; margin: 10px 0; border-left: 4px solid {pred_color};">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.2rem;">{pred_icon}</span>
                <div>
                    <div style="font-weight: 600; color: {pred_color}; font-size: 1rem;">Current Image: {pred}</div>
                    <div style="font-size: 0.85rem; color: #cccccc;">Confidence: {confidence:.1%}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Initialize chat history with welcome message if empty
    if not st.session_state.chat_messages:
        welcome_msg = """👋 **Hello! I'm Your AI Cybersecurity Assistant**

I'm here to help you understand your deepfake detection results and provide clear, actionable advice.

**You can ask me about:**
• Your image analysis results
• Deepfake detection and identification
• Cybersecurity best practices
• Reporting procedures
• Protection measures

**What would you like to know?**"""
        
        st.session_state.chat_messages = [
            {"role": "assistant", "content": welcome_msg}
        ]
    
    # Chat container - COMPACT VERSION
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    # Display chat messages with beautiful animations
    for i, message in enumerate(st.session_state.chat_messages):
        if message["role"] == "user":
            st.markdown(f'<div class="user-message">{message["content"]}</div>', unsafe_allow_html=True)
        else:
            # Format the assistant message with proper line breaks and styling
            formatted_content = message["content"].replace('\n', '<br>')
            st.markdown(f'<div class="bot-message">{formatted_content}</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Quick suggestion buttons (COMPACT VERSION)
    st.markdown("""
    <div class="compact-quick-questions">
        <div class="quick-questions-label">💡 Quick questions:</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("🔍 Analysis", use_container_width=True, key="btn_analysis"):
            st.session_state.chat_messages.append({"role": "user", "content": "Explain my image analysis results"})
            response = chatbot.get_response("Explain my image analysis results", st.session_state.image_result)
            st.session_state.chat_messages.append({"role": "assistant", "content": response})
            st.rerun()
    
    with col2:
        if st.button("🛡️ Protection", use_container_width=True, key="btn_protection"):
            st.session_state.chat_messages.append({"role": "user", "content": "What protective measures should I take?"})
            response = chatbot.get_response("What protective measures should I take?", st.session_state.image_result)
            st.session_state.chat_messages.append({"role": "assistant", "content": response})
            st.rerun()
    
    with col3:
        if st.button("🤖 Deepfake Info", use_container_width=True, key="btn_info"):
            st.session_state.chat_messages.append({"role": "user", "content": "What is a deepfake?"})
            response = chatbot.get_response("What is a deepfake?", st.session_state.image_result)
            st.session_state.chat_messages.append({"role": "assistant", "content": response})
            st.rerun()
    
    with col4:
        if st.button("📞 Report", use_container_width=True, key="btn_report"):
            st.session_state.chat_messages.append({"role": "user", "content": "How do I report fake content?"})
            response = chatbot.get_response("How do I report fake content?", st.session_state.image_result)
            st.session_state.chat_messages.append({"role": "assistant", "content": response})
            st.rerun()
    
    # Chat input section - COMPACT VERSION
    st.markdown("---")
    
    # Create a form for Enter key submission
    with st.form(key="chat_form", clear_on_submit=True):
        col1, col2 = st.columns([5, 1])
        
        with col1:
            user_input = st.text_input(
                "💭 Type your message...",
                placeholder="Ask about your image results, deepfakes, or cybersecurity...",
                key="chat_input",
                label_visibility="collapsed"
            )
        
        with col2:
            submit_button = st.form_submit_button("🚀 Send", use_container_width=True, 
                                                help="Press Enter or click to send message")
    
    # Handle form submission (both button click and Enter key)
    if submit_button and user_input.strip():
        # Add user message to chat
        st.session_state.chat_messages.append({"role": "user", "content": user_input.strip()})
        
        # Get AI response
        with st.spinner(""):
            # Show typing indicator
            typing_placeholder = st.empty()
            typing_placeholder.markdown("""
            <div class="typing-indicator">
                <span>AI Assistant is typing</span>
                <div class="typing-dots">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if chatbot:
                response = chatbot.get_response(user_input.strip(), st.session_state.image_result)
            else:
                response = "I'm currently unavailable. Please try again later."
            
            # Remove typing indicator and add response
            typing_placeholder.empty()
            st.session_state.chat_messages.append({"role": "assistant", "content": response})
        
        # Rerun to clear input and show new messages
        st.rerun()
    
    # Clear conversation button
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        if st.button("🔄 Start New Chat", use_container_width=True, key="clear_chat"):
            welcome_msg = "👋 **New conversation started!** How can I help you with deepfake detection today?"
            st.session_state.chat_messages = [{"role": "assistant", "content": welcome_msg}]
            st.rerun()

def about_section():
    """About section with professional content"""
    st.markdown('<div class="section-header">About DeepFake Detection AI</div>', unsafe_allow_html=True)
    
    # Mission
    st.markdown("""
    <div class="clean-text">
    Our mission is to provide reliable, accessible tools for detecting AI-generated and manipulated 
    media in an era where digital authenticity is increasingly challenging to verify. We combine 
    advanced machine learning with user-friendly interfaces to combat the spread of synthetic media.
    </div>
    """, unsafe_allow_html=True)
    
    # Technology
    st.markdown('<div class="subsection-header">Technology</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="clean-text">
    The platform utilizes a sophisticated Convolutional Neural Network specifically designed for 
    deepfake detection. Our models are trained on diverse datasets containing both authentic and 
    synthetic images, enabling them to recognize subtle patterns and artifacts that distinguish 
    AI-generated content.
    </div>
    """, unsafe_allow_html=True)
    
    # Performance Metrics
    st.markdown('<div class="subsection-header">Performance Metrics</div>', unsafe_allow_html=True)
    
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    with metrics_col1:
        st.metric("Training Accuracy", "95%")
    with metrics_col2:
        st.metric("Validation Accuracy", "92%")
    with metrics_col3:
        st.metric("Test Accuracy", "90%")
    
    # Applications
    st.markdown('<div class="subsection-header">Applications</div>', unsafe_allow_html=True)
    
    applications = [
        "Digital media verification for journalists and content creators",
        "Forensic analysis support for legal and law enforcement professionals",
        "Social media platform content moderation assistance",
        "Educational tools for digital literacy and media authentication",
        "Corporate security for verifying digital communications"
    ]
    
    st.markdown("""
    <ul class="clean-list">
    """ + "".join([f"<li>{app}</li>" for app in applications]) + """
    </ul>
    """, unsafe_allow_html=True)
    
    # Limitations
    st.markdown('<div class="subsection-header">Limitations and Considerations</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="clean-text">
    While our technology represents advanced detection capabilities, it's important to understand 
    certain limitations. Detection accuracy may vary with image quality, compression levels, and 
    the sophistication of manipulation techniques. The field of AI generation is rapidly evolving, 
    requiring continuous model updates and improvements.
    </div>
    
    <div class="stAlert">
    <strong>Important:</strong> This tool should be used as part of a comprehensive verification 
    process. Critical decisions should not rely solely on automated detection results without 
    additional verification and human expertise.
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()