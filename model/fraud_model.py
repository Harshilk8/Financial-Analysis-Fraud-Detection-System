import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

class CreditCardFraudModel:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.model_path = "model/fraud_model.joblib"
        self.scaler_path = "model/scaler.joblib"
        
        # Load or create model
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            self.load_model()
        else:
            self.train_model()

    def train_model(self):
        """
        Train a more sophisticated fraud detection model using synthetic data
        that mimics real credit card transaction patterns
        """
        # Initialize model with optimized hyperparameters
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            class_weight='balanced',
            random_state=42
        )
        
        self.scaler = StandardScaler()
        
        # Generate synthetic training data
        np.random.seed(42)
        
        # Normal transactions parameters
        n_normal = 10000
        normal_amounts = np.exp(np.random.normal(4, 1.5, n_normal))  # Log-normal distribution
        normal_times = np.random.uniform(0, 24*3600, n_normal)  # Time in seconds
        normal_freq = np.random.poisson(10, n_normal)  # Transaction frequency
        
        # Fraudulent transactions parameters
        n_fraud = int(n_normal * 0.01)  # 1% fraud rate
        fraud_amounts = np.exp(np.random.normal(6, 2, n_fraud))  # Higher amounts
        fraud_times = np.random.uniform(0, 24*3600, n_fraud)  # Random times
        fraud_freq = np.random.poisson(30, n_fraud)  # Higher frequency
        
        # Combine features
        X_normal = np.column_stack([normal_amounts, normal_times, normal_freq])
        X_fraud = np.column_stack([fraud_amounts, fraud_times, fraud_freq])
        
        X = np.vstack([X_normal, X_fraud])
        y = np.hstack([np.zeros(n_normal), np.ones(n_fraud)])
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        
        # Save model and scaler
        self.save_model()

    def predict(self, features):
        """
        Predict fraud probability for new transactions
        
        Args:
            features (numpy.ndarray): Array of transaction features
                                    [amount, time, frequency]
        
        Returns:
            numpy.ndarray: Array of fraud probabilities
        """
        if self.model is None or self.scaler is None:
            self.train_model()
            
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Get probability predictions
        return self.model.predict_proba(features_scaled)[:, 1]

    def save_model(self):
        """Save the trained model and scaler"""
        os.makedirs("model", exist_ok=True)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)

    def load_model(self):
        """Load the trained model and scaler"""
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

    def get_feature_importance(self):
        """
        Get the importance of each feature in the model
        
        Returns:
            dict: Feature names and their importance scores
        """
        if self.model is None:
            self.train_model()
            
        feature_names = ['Amount', 'Time', 'Frequency']
        importance_scores = self.model.feature_importances_
        
        return dict(zip(feature_names, importance_scores))

    def evaluate_transaction(self, amount, time, frequency):
        """
        Evaluate a single transaction
        
        Args:
            amount (float): Transaction amount
            time (float): Transaction time (in seconds from start of day)
            frequency (int): Number of transactions in recent history
            
        Returns:
            float: Fraud probability
        """
        features = np.array([[amount, time, frequency]])
        return self.predict(features)[0]
