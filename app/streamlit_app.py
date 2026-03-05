import streamlit as st
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predict import SentimentPredictor
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from wordcloud import WordCloud
import time
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .sentiment-positive {
        color: #28a745;
        font-size: 1.5rem;
        font-weight: bold;
        padding: 10px;
        background-color: #d4edda;
        border-radius: 10px;
        text-align: center;
    }
    .sentiment-negative {
        color: #dc3545;
        font-size: 1.5rem;
        font-weight: bold;
        padding: 10px;
        background-color: #f8d7da;
        border-radius: 10px;
        text-align: center;
    }
    .confidence-high {
        background-color: #28a745;
        color: white;
        padding: 5px 10px;
        border-radius: 20px;
        display: inline-block;
    }
    .confidence-medium {
        background-color: #ffc107;
        color: black;
        padding: 5px 10px;
        border-radius: 20px;
        display: inline-block;
    }
    .confidence-low {
        background-color: #dc3545;
        color: white;
        padding: 5px 10px;
        border-radius: 20px;
        display: inline-block;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
    <div class="main-header">
        <h1>😊 Sentiment Analysis using LSTM</h1>
        <p>Deep Learning model trained on 100,000 balanced tweets (50K positive, 50K negative)</p>
    </div>
""", unsafe_allow_html=True)

# Initialize predictor
@st.cache_resource
def load_predictor():
    return SentimentPredictor(threshold=0.5)

try:
    predictor = load_predictor()
    model_loaded = True
except Exception as e:
    st.error(f"⚠️ Error loading model: {e}")
    st.info("Please make sure the model is trained first by running: `python main.py --mode train`")
    model_loaded = False

# Sidebar
with st.sidebar:
    st.header("📊 Model Information")
    
    st.markdown("""
    ### Dataset
    - **Source:** Sentiment140
    - **Samples:** 100,000 (balanced)
    - **Positive:** 50,000 tweets
    - **Negative:** 50,000 tweets
    
    ### Model Architecture
    - Embedding Layer (100 dimensions)
    - LSTM Layers (128 & 64 units)
    - Dropout (0.5)
    - Dense Output Layer
    """)
    
    st.markdown("---")
    
    st.header("⚙️ Settings")
    confidence_threshold = st.slider(
        "Prediction Threshold",
        min_value=0.3,
        max_value=0.7,
        value=0.5,
        step=0.05,
        help="Adjust the threshold for positive/negative classification"
    )
    
    show_cleaned_text = st.checkbox("Show cleaned text", value=True)
    
    st.markdown("---")
    
    st.header("📈 Performance Metrics")
    
    # Metrics from balanced model
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Accuracy", "82%", "±2%")
        st.metric("Precision", "83%", "±2%")
    with col2:
        st.metric("Recall", "81%", "±2%")
        st.metric("F1-Score", "82%", "±2%")

# Main content
if model_loaded:
    # Create tabs for different functionalities
    tab1, tab2, tab3 = st.tabs(["🔍 Single Analysis", "📊 Batch Analysis", "ℹ️ About"])
    
    with tab1:
        st.subheader("📝 Enter Text for Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Text input
            text_input = st.text_area(
                "Enter your text here:",
                height=150,
                placeholder="Type or paste your text here...",
                key="single_input"
            )
            
            # Sample buttons
            st.markdown("**Try examples:**")
            sample_col1, sample_col2, sample_col3, sample_col4 = st.columns(4)
            
            with sample_col1:
                if st.button("😊 Very Positive"):
                    text_input = "This is absolutely amazing! I love everything about it!"
            with sample_col2:
                if st.button("🙂 Positive"):
                    text_input = "It's pretty good, I like it."
            with sample_col3:
                if st.button("😐 Neutral"):
                    text_input = "It's okay, nothing special."
            with sample_col4:
                if st.button("😞 Negative"):
                    text_input = "This is terrible, I hate it."
            
            # Analyze button
            if st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True):
                if text_input:
                    with st.spinner("Analyzing sentiment..."):
                        time.sleep(0.5)  # Simulate processing
                        result = predictor.predict_with_confidence(text_input)
                    
                    # Display results
                    st.markdown("---")
                    st.subheader("📊 Analysis Results")
                    
                    # Results in columns
                    res_col1, res_col2 = st.columns(2)
                    
                    with res_col1:
                        # Sentiment display
                        if result['sentiment'] == "Positive":
                            st.markdown(f"<div class='sentiment-positive'>😊 {result['sentiment']}</div>", 
                                      unsafe_allow_html=True)
                        else:
                            st.markdown(f"<div class='sentiment-negative'>😞 {result['sentiment']}</div>", 
                                      unsafe_allow_html=True)
                    
                    with res_col2:
                        # Confidence level
                        confidence_class = {
                            'High': 'confidence-high',
                            'Medium': 'confidence-medium',
                            'Low': 'confidence-low'
                        }.get(result['confidence_level'], '')
                        
                        st.markdown(f"**Confidence Level:**")
                        st.markdown(f"<span class='{confidence_class}'>{result['confidence_level']}</span>", 
                                  unsafe_allow_html=True)
                        st.markdown(f"**Confidence:** {result['confidence']:.1%}")
                    
                    # Confidence gauge
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = result['confidence'] * 100,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Confidence Score"},
                        gauge = {
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 50], 'color': "lightgray"},
                                {'range': [50, 75], 'color': "gray"},
                                {'range': [75, 100], 'color': "darkgray"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 50
                            }
                        }
                    ))
                    
                    fig.update_layout(height=250)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Additional info
                    if show_cleaned_text:
                        st.markdown(f"**Cleaned Text:**")
                        st.info(result['cleaned_text'])
                    
                    st.markdown(f"**Probability Score:** {result['probability']:.4f}")
                    
                else:
                    st.warning("⚠️ Please enter some text to analyze.")
        
        with col2:
            st.subheader("ℹ️ How it works")
            st.info("""
            1. Enter your text or click an example
            2. Click 'Analyze Sentiment'
            3. Get instant results with confidence score
            
            The model processes your text through:
            - Cleaning and preprocessing
            - Tokenization
            - LSTM neural network
            - Sentiment classification
            """)
    
    with tab2:
        st.subheader("📊 Batch Analysis")
        
        st.markdown("Enter multiple texts (one per line) for batch analysis:")
        
        batch_text = st.text_area(
            "Batch input:",
            height=200,
            placeholder="Enter one text per line...\nExample:\nI love this!\nThis is terrible.\nIt's okay I guess.",
            key="batch_input"
        )
        
        if st.button("📊 Analyze Batch", type="primary"):
            if batch_text:
                texts = [t.strip() for t in batch_text.split('\n') if t.strip()]
                
                with st.spinner(f"Analyzing {len(texts)} texts..."):
                    results = predictor.analyze_sentiment_distribution(texts)
                
                # Summary metrics
                st.markdown("---")
                st.subheader("Batch Summary")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Texts", results['total'])
                with col2:
                    st.metric("Positive", results['positive'], 
                             f"{results['positive_percentage']:.1f}%")
                with col3:
                    st.metric("Negative", results['negative'],
                             f"{results['negative_percentage']:.1f}%")
                with col4:
                    st.metric("Avg Confidence", 
                             f"{np.mean([r['confidence'] for r in results['results']]):.1%}")
                
                # Pie chart
                fig = px.pie(
                    values=[results['positive'], results['negative']],
                    names=['Positive', 'Negative'],
                    title='Sentiment Distribution',
                    color_discrete_sequence=['#28a745', '#dc3545']
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed results table
                st.subheader("Detailed Results")
                
                results_df = pd.DataFrame([
                    {
                        'Text': r['text'][:50] + '...' if len(r['text']) > 50 else r['text'],
                        'Sentiment': r['sentiment'],
                        'Confidence': f"{r['confidence']:.1%}",
                        'Level': r['confidence_level']
                    }
                    for r in results['results']
                ])
                
                st.dataframe(results_df, use_container_width=True)
                
            else:
                st.warning("⚠️ Please enter texts to analyze.")
    
    with tab3:
        st.subheader("ℹ️ About the Project")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 📊 Dataset
            - **Source:** Sentiment140 dataset
            - **Size:** 100,000 tweets (balanced)
            - **Classes:** Positive (50,000) and Negative (50,000)
            - **Preprocessing:** Lowercasing, punctuation removal, stopword removal, lemmatization
            
            ### 🧠 Model Architecture
            ```python
            Model: Sequential([
                Embedding(10000, 100, input_length=50),
                LSTM(128, dropout=0.2, return_sequences=True),
                LSTM(64, dropout=0.2),
                Dense(64, activation='relu'),
                Dropout(0.5),
                Dense(1, activation='sigmoid')
            ]""")