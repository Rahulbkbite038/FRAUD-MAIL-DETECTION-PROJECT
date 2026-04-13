import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import pickle
import re

class FraudEmailTrainer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
    def load_dataset(self, filepath):
        """Load email dataset (replace with actual dataset)"""
        # In production, load from CSV file
        # For demo, create synthetic data
        emails = []
        labels = []
        
        # Fraud patterns
        fraud_patterns = [
            "urgent verify account click link",
            "congratulations you won prize money",
            "account suspended immediate action required",
            "irs tax payment overdue",
            "paypal limited access verify now",
            "bank account compromised update information",
            "nigerian prince inheritance",
            "lottery winner claim prize",
            "work from home earn thousands",
            "password expired click here to reset"
        ]
        
        # Legitimate patterns
        legit_patterns = [
            "meeting scheduled tomorrow afternoon",
            "project update attached please review",
            "invoice for recent purchase",
            "team lunch confirmation",
            "monthly report q4 results",
            "password reset request received",
            "order shipped tracking number",
            "newsletter subscription",
            "thank you for your purchase",
            "account statement available"
        ]
        
        # Generate training data
        for _ in range(500):
            emails.append(np.random.choice(fraud_patterns))
            labels.append(1)
            emails.append(np.random.choice(legit_patterns))
            labels.append(0)
        
        return emails, labels
    
    def extract_features(self, text):
        """Extract custom features"""
        features = {}
        
        # URL presence
        features['has_url'] = 1 if re.search(r'http[s]?://', text) else 0
        
        # Urgency words
        urgency_words = ['urgent', 'immediately', 'asap', 'action required']
        features['urgency_count'] = sum(1 for word in urgency_words if word in text.lower())
        
        # Suspicious phrases
        suspicious = ['verify', 'account', 'limited', 'suspended', 'click']
        features['suspicious_count'] = sum(1 for word in suspicious if word in text.lower())
        
        return features
    
    def train(self):
        """Train the model"""
        print("Loading dataset...")
        emails, labels = self.load_dataset(None)
        
        print("Vectorizing emails...")
        X = self.vectorizer.fit_transform(emails)
        
        print("Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
        
        print("Training model...")
        self.model.fit(X_train, y_train)
        
        print("Evaluating model...")
        y_pred = self.model.predict(X_test)
        
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return self.model, self.vectorizer
    
    def save_model(self, model_path='models/fraud_model.pkl', vectorizer_path='models/vectorizer.pkl'):
        """Save trained model"""
        import os
        os.makedirs('models', exist_ok=True)
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.vectorizer, vectorizer_path)
        print(f"Model saved to {model_path}")
        print(f"Vectorizer saved to {vectorizer_path}")

if __name__ == "__main__":
    trainer = FraudEmailTrainer()
    model, vectorizer = trainer.train()
    trainer.save_model()