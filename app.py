from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import re
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
from datetime import datetime
import json
import hashlib

app = Flask(__name__)
CORS(app)

class FraudEmailDetector:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.load_or_train_model()
        
    def extract_features(self, email_text):
        """Extract additional features from email"""
        features = {}
        
        # Urgency indicators
        urgency_words = ['urgent', 'immediately', 'asap', 'action required', 
                        'verify now', 'account suspended', 'click here']
        features['urgency_score'] = sum(1 for word in urgency_words 
                                       if word in email_text.lower())
        
        # Suspicious patterns
        suspicious_patterns = [
            r'\bverify\s+your\s+account\b',
            r'\bpassword\s+expired\b',
            r'\bclick\s+here\b',
            r'\blimited\s+time\b',
            r'\birs\b',
            r'\bpaypal\b',
            r'\bbank\s+account\b',
            r'\bcredit\s+card\b'
        ]
        features['pattern_matches'] = sum(1 for pattern in suspicious_patterns 
                                         if re.search(pattern, email_text.lower()))
        
        # URL count
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+])+'
        features['url_count'] = len(re.findall(url_pattern, email_text))
        
        # Suspicious keywords
        fraud_keywords = ['lottery', 'prize', 'won', 'congratulations', 
                         'inheritance', 'prince', 'dollars', 'transfer',
                         'western union', 'money gram', 'nigerian']
        features['fraud_keywords'] = sum(1 for keyword in fraud_keywords 
                                        if keyword in email_text.lower())
        
        # Exclamation marks (urgency)
        features['exclamation_count'] = email_text.count('!')
        
        # Length of email
        features['email_length'] = len(email_text)
        
        return features
    
    def load_or_train_model(self):
        """Load pre-trained model or train a new one"""
        try:
            # Try to load existing model
            self.model = joblib.load('models/fraud_detector_model.pkl')
            self.vectorizer = joblib.load('models/vectorizer.pkl')
            print("Model loaded successfully!")
        except:
            print("Training new model...")
            self.train_model()
    
    def train_model(self):
        """Train the fraud detection model"""
        # Sample training data (in production, use real dataset)
        emails = [
            # Fraud emails
            ("URGENT: Your account will be suspended. Click here to verify: http://fake-link.com", 1),
            ("Congratulations! You won $1,000,000. Send $100 to claim your prize", 1),
            ("Your PayPal account has been limited. Verify now: http://scam.com", 1),
            ("IRS: You owe taxes. Pay immediately or face legal action", 1),
            ("Bank of America: Unusual activity detected. Confirm your details", 1),
            ("Dear customer, your Netflix subscription has expired. Update payment", 1),
            ("You've been selected for a job paying $5000/week. Send your details", 1),
            
            # Legitimate emails
            ("Your meeting is scheduled for tomorrow at 2 PM", 0),
            ("Monthly report attached. Please review and provide feedback", 0),
            ("Invoice #12345 for your recent purchase", 0),
            ("Team lunch on Friday, please confirm attendance", 0),
            ("Project update: All milestones achieved this quarter", 0),
            ("Password reset request for your account", 0),
            ("Your order has been shipped. Tracking number: 1Z999AA", 0),
        ]
        
        email_texts = [email[0] for email in emails]
        labels = [email[1] for email in emails]
        
        # Create pipeline with TF-IDF vectorizer and classifier
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        X = self.vectorizer.fit_transform(email_texts)
        
        self.model = MultinomialNB()
        self.model.fit(X, labels)
        
        # Save model
        import os
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.model, 'models/fraud_detector_model.pkl')
        joblib.dump(self.vectorizer, 'models/vectorizer.pkl')
        print("Model trained and saved!")
    
    def predict(self, email_text):
        """Predict if email is fraud or legitimate"""
        # Transform text using vectorizer
        text_features = self.vectorizer.transform([email_text])
        
        # Get prediction and probability
        prediction = self.model.predict(text_features)[0]
        probability = self.model.predict_proba(text_features)[0]
        
        # Extract additional features
        additional_features = self.extract_features(email_text)
        
        # Combine scores
        fraud_score = probability[1] if prediction == 1 else probability[0]
        
        # Adjust score based on additional features
        if additional_features['urgency_score'] > 2:
            fraud_score += 0.1
        if additional_features['pattern_matches'] > 1:
            fraud_score += 0.15
        if additional_features['url_count'] > 0:
            fraud_score += 0.1
        if additional_features['fraud_keywords'] > 2:
            fraud_score += 0.2
        
        fraud_score = min(fraud_score, 1.0)  # Cap at 1.0
        
        return {
            'is_fraud': bool(prediction),
            'confidence': float(fraud_score),
            'features': additional_features,
            'prediction': 'FRAUD' if prediction == 1 else 'LEGITIMATE',
            'risk_level': self.get_risk_level(fraud_score)
        }
    
    def get_risk_level(self, score):
        """Get risk level based on fraud score"""
        if score >= 0.7:
            return "HIGH RISK"
        elif score >= 0.4:
            return "MEDIUM RISK"
        else:
            return "LOW RISK"

# Initialize detector
detector = FraudEmailDetector()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/detect', methods=['POST'])
def detect_fraud():
    try:
        data = request.json
        email_text = data.get('email', '')
        
        if not email_text:
            return jsonify({'error': 'No email content provided'}), 400
        
        # Get prediction
        result = detector.predict(email_text)
        
        # Add timestamp
        result['timestamp'] = datetime.now().isoformat()
        
        # Generate report ID
        report_id = hashlib.md5(f"{email_text}{datetime.now()}".encode()).hexdigest()[:8]
        result['report_id'] = report_id
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch-detect', methods=['POST'])
def batch_detect():
    """Detect fraud for multiple emails at once"""
    try:
        data = request.json
        emails = data.get('emails', [])
        
        if not emails:
            return jsonify({'error': 'No emails provided'}), 400
        
        results = []
        for email in emails:
            result = detector.predict(email)
            results.append(result)
        
        # Summary statistics
        fraud_count = sum(1 for r in results if r['is_fraud'])
        
        return jsonify({
            'total_emails': len(emails),
            'fraud_count': fraud_count,
            'legitimate_count': len(emails) - fraud_count,
            'results': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': detector.model is not None,
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)