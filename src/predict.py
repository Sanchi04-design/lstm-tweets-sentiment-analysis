import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from data_preprocessing import DataPreprocessor

class SentimentPredictor:
    def __init__(self, model_path='../models/lstm_model.h5',
                 tokenizer_path='../models/tokenizer.pkl',
                 max_sequence_length=50,
                 threshold=0.5):  # Can adjust threshold based on business needs
        self.max_sequence_length = max_sequence_length
        self.threshold = threshold
        self.preprocessor = DataPreprocessor(max_sequence_length=max_sequence_length)
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = load_model(model_path)
        
        # Load tokenizer
        print(f"Loading tokenizer from {tokenizer_path}...")
        self.tokenizer = self.preprocessor.load_tokenizer(tokenizer_path)
        
        print("Model and tokenizer loaded successfully!")
        print(f"Model trained on balanced dataset (50k positive, 50k negative)")
        print(f"Current prediction threshold: {threshold}")
        
    def predict_sentiment(self, text, threshold=None):
        """
        Predict sentiment for a single text
        """
        if threshold is None:
            threshold = self.threshold
            
        # Preprocess text
        cleaned_text = self.preprocessor.preprocess_text(text)
        
        # Convert to sequence
        sequence = self.tokenizer.texts_to_sequences([cleaned_text])
        
        # Pad sequence
        padded = pad_sequences(sequence, maxlen=self.max_sequence_length,
                              padding='post', truncating='post')
        
        # Predict
        probability = self.model.predict(padded, verbose=0)[0][0]
        
        # Determine sentiment
        sentiment = "Positive" if probability > threshold else "Negative"
        confidence = probability if probability > threshold else 1 - probability
        
        return {
            'text': text,
            'cleaned_text': cleaned_text,
            'sentiment': sentiment,
            'confidence': float(confidence),
            'probability': float(probability),
            'threshold_used': threshold
        }
    
    def predict_with_confidence(self, text):
        """
        Predict with confidence level interpretation
        """
        result = self.predict_sentiment(text)
        
        # Add confidence level
        if result['confidence'] >= 0.8:
            result['confidence_level'] = 'High'
        elif result['confidence'] >= 0.6:
            result['confidence_level'] = 'Medium'
        else:
            result['confidence_level'] = 'Low'
            
        return result
    
    def predict_batch(self, texts):
        """
        Predict sentiment for multiple texts
        """
        results = []
        for text in texts:
            results.append(self.predict_with_confidence(text))
        return results
    
    def analyze_sentiment_distribution(self, texts):
        """
        Analyze sentiment distribution for multiple texts
        """
        results = self.predict_batch(texts)
        
        sentiments = [r['sentiment'] for r in results]
        positive_count = sentiments.count('Positive')
        negative_count = sentiments.count('Negative')
        
        return {
            'total': len(texts),
            'positive': positive_count,
            'negative': negative_count,
            'positive_percentage': (positive_count / len(texts)) * 100,
            'negative_percentage': (negative_count / len(texts)) * 100,
            'results': results
        }
    
    def get_sentiment_score(self, text):
        """
        Get sentiment score between 0 and 1
        0 = Very Negative, 1 = Very Positive
        """
        result = self.predict_sentiment(text)
        return result['probability']

if __name__ == "__main__":
    # Example usage
    predictor = SentimentPredictor(threshold=0.5)
    
    # Test with sample texts
    test_texts = [
        "I love this product! It's amazing!",
        "This is terrible, I hate it.",
        "The movie was okay, nothing special.",
        "Absolutely fantastic experience!",
        "Worst service ever, very disappointed.",
        "It's good but could be better."
    ]
    
    print("\n" + "="*60)
    print("SENTIMENT PREDICTION EXAMPLES (Balanced Model)")
    print("="*60)
    
    for text in test_texts:
        result = predictor.predict_with_confidence(text)
        print(f"\n📝 Text: {result['text']}")
        print(f"🧹 Cleaned: {result['cleaned_text']}")
        print(f"🎯 Sentiment: {result['sentiment']}")
        print(f"📊 Confidence: {result['confidence']:.2%} ({result['confidence_level']})")
        print(f"📈 Probability Score: {result['probability']:.4f}")
        print("-" * 60)
    
    # Batch analysis example
    print("\n" + "="*60)
    print("BATCH ANALYSIS")
    print("="*60)
    distribution = predictor.analyze_sentiment_distribution(test_texts)
    print(f"Total texts: {distribution['total']}")
    print(f"Positive: {distribution['positive']} ({distribution['positive_percentage']:.1f}%)")
    print(f"Negative: {distribution['negative']} ({distribution['negative_percentage']:.1f}%)")