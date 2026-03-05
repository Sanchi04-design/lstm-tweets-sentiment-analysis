import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

class DataPreprocessor:
    def __init__(self, max_vocab_size=10000, max_sequence_length=50):
        self.max_vocab_size = max_vocab_size
        self.max_sequence_length = max_sequence_length
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.tokenizer = None
        
    def load_and_balance_data(self, file_path, neg_samples=50000, pos_samples=50000):
        """
        Load Sentiment140 dataset and create balanced dataset
        """
        columns = ['target', 'id', 'date', 'flag', 'user', 'text']
        
        print("Loading dataset...")
        df = pd.read_csv(file_path, encoding='latin-1', names=columns)
        
        print(f"Original dataset shape: {df.shape}")
        print(f"Original distribution:\n{df['target'].value_counts()}")
        
        # Take balanced samples
        df_neg = df[df['target'] == 0].sample(neg_samples, random_state=42)
        df_pos = df[df['target'] == 4].sample(pos_samples, random_state=42)
        
        # Combine and shuffle
        df = pd.concat([df_neg, df_pos])
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Convert sentiment: 0->0 (negative), 4->1 (positive)
        df['sentiment'] = df['target'].apply(lambda x: 1 if x == 4 else 0)
        df = df[['text', 'sentiment']]
        
        print(f"\nBalanced dataset shape: {df.shape}")
        print(f"Sentiment distribution after balancing:\n{df['sentiment'].value_counts()}")
        print(f"Positive ratio: {df['sentiment'].mean():.2f}")
        
        return df
    
    def clean_text(self, text):
        """
        Clean text data
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_stopwords(self, text):
        """
        Remove stopwords from text
        """
        words = text.split()
        words = [w for w in words if w not in self.stop_words]
        return ' '.join(words)
    
    def lemmatize_text(self, text):
        """
        Lemmatize text
        """
        words = text.split()
        words = [self.lemmatizer.lemmatize(w) for w in words]
        return ' '.join(words)
    
    def preprocess_text(self, text):
        """
        Complete text preprocessing pipeline
        """
        text = self.clean_text(text)
        text = self.remove_stopwords(text)
        text = self.lemmatize_text(text)
        return text
    
    def prepare_data(self, df, test_size=0.2):
        """
        Prepare data for training
        """
        # Preprocess text
        print("Preprocessing text...")
        df['cleaned_text'] = df['text'].apply(self.preprocess_text)
        
        # Split data (stratified to maintain balance)
        X_train, X_test, y_train, y_test = train_test_split(
            df['cleaned_text'], df['sentiment'], 
            test_size=test_size, random_state=42, 
            stratify=df['sentiment']  # Maintain class balance
        )
        
        print(f"Training set size: {len(X_train)}")
        print(f"Testing set size: {len(X_test)}")
        print(f"Training distribution:\n{y_train.value_counts()}")
        print(f"Testing distribution:\n{y_test.value_counts()}")
        
        # Fit tokenizer
        print("\nFitting tokenizer...")
        self.tokenizer = Tokenizer(num_words=self.max_vocab_size, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(X_train)
        
        # Convert to sequences
        X_train_seq = self.tokenizer.texts_to_sequences(X_train)
        X_test_seq = self.tokenizer.texts_to_sequences(X_test)
        
        # Pad sequences
        X_train_pad = pad_sequences(X_train_seq, maxlen=self.max_sequence_length, 
                                   padding='post', truncating='post')
        X_test_pad = pad_sequences(X_test_seq, maxlen=self.max_sequence_length, 
                                  padding='post', truncating='post')
        
        print(f"Training data shape: {X_train_pad.shape}")
        print(f"Testing data shape: {X_test_pad.shape}")
        
        return X_train_pad, X_test_pad, y_train, y_test
    
    def save_tokenizer(self, file_path):
        """
        Save tokenizer to file
        """
        if self.tokenizer:
            with open(file_path, 'wb') as f:
                pickle.dump(self.tokenizer, f)
            print(f"Tokenizer saved to {file_path}")
    
    def load_tokenizer(self, file_path):
        """
        Load tokenizer from file
        """
        with open(file_path, 'rb') as f:
            self.tokenizer = pickle.load(f)
        print(f"Tokenizer loaded from {file_path}")
        return self.tokenizer

if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor()
    df = preprocessor.load_and_balance_data(
        '../data/tweets.csv', 
        neg_samples=50000, 
        pos_samples=50000
    )
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    preprocessor.save_tokenizer('../models/tokenizer.pkl')
    
    # Verify balance
    print(f"\nFinal verification:")
    print(f"Training positive ratio: {y_train.mean():.2f}")
    print(f"Testing positive ratio: {y_test.mean():.2f}")