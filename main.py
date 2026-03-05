#!/usr/bin/env python
"""
Main entry point for Sentiment Analysis LSTM Project
"""

import argparse
import os
import sys
from src.train import ModelTrainer
from src.predict import SentimentPredictor

def main():
    parser = argparse.ArgumentParser(description='Sentiment Analysis using LSTM')
    parser.add_argument('--mode', type=str, choices=['train', 'predict', 'app'],
                       default='app', help='Mode to run the project')
    parser.add_argument('--text', type=str, help='Text to analyze (for predict mode)')
    parser.add_argument('--neg_samples', type=int, default=50000,
                       help='Number of negative samples (default: 50000)')
    parser.add_argument('--pos_samples', type=int, default=50000,
                       help='Number of positive samples (default: 50000)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Prediction threshold (default: 0.5)')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        print("="*60)
        print("SENTIMENT ANALYSIS LSTM - TRAINING MODE")
        print("="*60)
        print(f"Using balanced dataset: {args.neg_samples} negative, {args.pos_samples} positive")
        print("="*60)
        
        trainer = ModelTrainer(
            neg_samples=args.neg_samples, 
            pos_samples=args.pos_samples
        )
        metrics = trainer.run_training_pipeline()
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Final Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']:.2%}")
        print(f"  Precision: {metrics['precision']:.2%}")
        print(f"  Recall:    {metrics['recall']:.2%}")
        print(f"  F1-Score:  {metrics['f1']:.2%}")
        print(f"  AUC-ROC:   {metrics['auc_roc']:.2%}")
        print("="*60)
        
    elif args.mode == 'predict':
        print("="*60)
        print("SENTIMENT ANALYSIS LSTM - PREDICTION MODE")
        print("="*60)
        print(f"Using threshold: {args.threshold}")
        print("="*60)
        
        if not args.text:
            print("Error: Please provide text to analyze using --text argument")
            sys.exit(1)
        
        predictor = SentimentPredictor(threshold=args.threshold)
        result = predictor.predict_with_confidence(args.text)
        
        print(f"\n📝 Original Text: {result['text']}")
        print(f"🧹 Cleaned Text: {result['cleaned_text']}")
        print(f"🎯 Sentiment: {result['sentiment']}")
        print(f"📊 Confidence: {result['confidence']:.2%} ({result['confidence_level']})")
        print(f"📈 Probability: {result['probability']:.4f}")
        print(f"⚙️ Threshold Used: {result['threshold_used']}")
        
    elif args.mode == 'app':
        print("="*60)
        print("SENTIMENT ANALYSIS LSTM - WEB APP MODE")
        print("="*60)
        print("Starting Streamlit app...")
        print("Model trained on 100k balanced dataset (50k positive, 50k negative)")
        print("="*60)
        os.system('streamlit run app/streamlit_app.py')

if __name__ == "__main__":
    main()