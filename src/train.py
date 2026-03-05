import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import DataPreprocessor
from model import SentimentLSTM
import os

class ModelTrainer:
    def __init__(self, data_path='../data/tweets.csv', 
                 model_save_path='../models/lstm_model.h5',
                 tokenizer_save_path='../models/tokenizer.pkl',
                 neg_samples=50000, pos_samples=50000):
        self.data_path = data_path
        self.model_save_path = model_save_path
        self.tokenizer_save_path = tokenizer_save_path
        self.neg_samples = neg_samples
        self.pos_samples = pos_samples
        self.preprocessor = DataPreprocessor()
        self.model_builder = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def prepare_data(self):
        """
        Load balanced data and prepare for training
        """
        print("="*50)
        print("STEP 1: Loading and Preparing Balanced Data")
        print("="*50)
        
        # Load balanced data
        df = self.preprocessor.load_and_balance_data(
            self.data_path, 
            neg_samples=self.neg_samples, 
            pos_samples=self.pos_samples
        )
        
        # Prepare data
        self.X_train, self.X_test, self.y_train, self.y_test = \
            self.preprocessor.prepare_data(df)
        
        # Save tokenizer
        self.preprocessor.save_tokenizer(self.tokenizer_save_path)
        
        print(f"\nData preparation completed!")
        print(f"Training samples: {len(self.y_train)} (Positive: {self.y_train.sum()})")
        print(f"Testing samples: {len(self.y_test)} (Positive: {self.y_test.sum()})")
        
    def build_and_train_model(self):
        """
        Build and train LSTM model
        """
        print("\n" + "="*50)
        print("STEP 2: Building and Training LSTM Model")
        print("="*50)
        
        # Initialize model builder
        self.model_builder = SentimentLSTM(
            max_vocab_size=self.preprocessor.max_vocab_size,
            max_sequence_length=self.preprocessor.max_sequence_length
        )
        
        # Build model
        self.model_builder.build_model()
        
        # Calculate class weights for balanced training (even though data is balanced,
        # this ensures any slight imbalance is handled)
        neg_count = len(self.y_train[self.y_train == 0])
        pos_count = len(self.y_train[self.y_train == 1])
        total = neg_count + pos_count
        
        weight_for_0 = (1 / neg_count) * (total / 2.0)
        weight_for_1 = (1 / pos_count) * (total / 2.0)
        
        class_weight = {0: weight_for_0, 1: weight_for_1}
        print(f"\nClass weights: {class_weight}")
        
        # Train model
        history = self.model_builder.train(
            self.X_train, self.y_train,
            validation_split=0.2,
            epochs=10,
            batch_size=64,
            class_weight=class_weight
        )
        
        # Save model
        self.model_builder.save_model(self.model_save_path)
        
        return history
    
    def evaluate_model(self):
        """
        Evaluate model performance on balanced test set
        """
        print("\n" + "="*50)
        print("STEP 3: Evaluating Model Performance")
        print("="*50)
        
        # Make predictions
        y_pred_prob = self.model_builder.model.predict(self.X_test)
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        auc_roc = roc_auc_score(self.y_test, y_pred_prob)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"AUC-ROC: {auc_roc:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred, 
                                   target_names=['Negative', 'Positive']))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.title(f'Confusion Matrix (Accuracy: {accuracy:.2%})')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Save confusion matrix plot
        os.makedirs('../plots', exist_ok=True)
        plt.savefig('../plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Plot ROC curve
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_prob)
        plt.plot(fpr, tpr, label=f'LSTM (AUC = {auc_roc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('../plots/roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc_roc': auc_roc,
            'confusion_matrix': cm
        }
    
    def plot_training_history(self, history):
        """
        Plot training history
        """
        plt.figure(figsize=(12, 4))
        
        # Plot accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.title('Model Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
        plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Model Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../plots/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_class_performance(self):
        """
        Detailed analysis of class-wise performance
        """
        print("\n" + "="*50)
        print("STEP 4: Class-wise Performance Analysis")
        print("="*50)
        
        # Make predictions
        y_pred_prob = self.model_builder.model.predict(self.X_test)
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        # Separate predictions by class
        neg_mask = (self.y_test == 0)
        pos_mask = (self.y_test == 1)
        
        neg_accuracy = accuracy_score(self.y_test[neg_mask], y_pred[neg_mask])
        pos_accuracy = accuracy_score(self.y_test[pos_mask], y_pred[pos_mask])
        
        print(f"\nNegative Class Accuracy: {neg_accuracy:.4f}")
        print(f"Positive Class Accuracy: {pos_accuracy:.4f}")
        
        # Prediction confidence distribution
        plt.figure(figsize=(10, 6))
        
        # Confidence for negative samples
        plt.hist(y_pred_prob[neg_mask], bins=30, alpha=0.5, 
                label='Actual Negative', color='red')
        # Confidence for positive samples
        plt.hist(y_pred_prob[pos_mask], bins=30, alpha=0.5, 
                label='Actual Positive', color='green')
        
        plt.axvline(x=0.5, color='black', linestyle='--', label='Threshold')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Confidence Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('../plots/confidence_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def run_training_pipeline(self):
        """
        Run complete training pipeline with balanced dataset
        """
        print("="*60)
        print("SENTIMENT ANALYSIS LSTM - TRAINING PIPELINE")
        print("="*60)
        print(f"Using balanced dataset: {self.neg_samples} negative, {self.pos_samples} positive")
        print("="*60)
        
        # Step 1: Prepare balanced data
        self.prepare_data()
        
        # Step 2: Build and train model
        history = self.build_and_train_model()
        
        # Step 3: Evaluate model
        metrics = self.evaluate_model()
        
        # Step 4: Plot training history
        self.plot_training_history(history)
        
        # Step 5: Analyze class performance
        self.analyze_class_performance()
        
        print("\n" + "="*60)
        print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Final Metrics on Balanced Test Set:")
        print(f"  Accuracy:  {metrics['accuracy']:.2%}")
        print(f"  Precision: {metrics['precision']:.2%}")
        print(f"  Recall:    {metrics['recall']:.2%}")
        print(f"  F1-Score:  {metrics['f1']:.2%}")
        print(f"  AUC-ROC:   {metrics['auc_roc']:.2%}")
        print("="*60)
        
        return metrics

if __name__ == "__main__":
    trainer = ModelTrainer(neg_samples=50000, pos_samples=50000)
    metrics = trainer.run_training_pipeline()