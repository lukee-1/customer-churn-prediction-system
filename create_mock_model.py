"""
Create a simple mock model for testing the dashboard.
"""
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import os

def create_mock_model():
    """Create a simple mock model for testing."""
    print("Creating mock model for testing...")
    
    # Create a simple logistic regression model
    model = LogisticRegression(random_state=42)
    
    # Create dummy training data with correct feature names
    feature_names = [
        'age', 'tenure', 'monthly_charges', 'total_charges',
        'num_services', 'support_tickets', 'days_since_last_login',
        'gender', 'senior_citizen', 'partner', 'dependents',
        'phone_service', 'multiple_lines', 'internet_service',
        'online_security', 'online_backup', 'device_protection',
        'tech_support', 'streaming_tv', 'streaming_movies',
        'contract', 'paperless_billing', 'payment_method'
    ]
    
    X_train = np.random.randn(100, 23)  # 23 features
    y_train = np.random.randint(0, 2, 100)
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Create a simple preprocessor
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    # Save model and preprocessor
    model_data = {
        'model': model,
        'model_name': 'logistic_regression',
        'model_version': 'mock_20231230_210000',
        'metrics': {
            'accuracy': 0.85,
            'precision': 0.82,
            'recall': 0.78,
            'f1': 0.80,
            'roc_auc': 0.87
        },
        'feature_names': feature_names,  # Use real feature names
        'trained_at': '2023-12-30T21:00:00'
    }
    
    # Create model directory
    os.makedirs('ml/models', exist_ok=True)
    
    # Save model
    model_path = 'ml/models/mock_model.joblib'
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    # Save preprocessor with correct feature names
    preprocessor_data = {
        'preprocessor': scaler,
        'feature_names': feature_names,  # Use real feature names
        'numerical_features': ['age', 'tenure', 'monthly_charges', 'total_charges', 'num_services', 'support_tickets', 'days_since_last_login'],
        'categorical_features': ['gender', 'senior_citizen', 'partner', 'dependents', 'phone_service', 'multiple_lines', 'internet_service', 'online_security', 'online_backup', 'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies', 'contract', 'paperless_billing', 'payment_method'],
        'is_fitted': True
    }
    
    preprocessor_path = 'ml/models/mock_preprocessor.joblib'
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor_data, f)
    
    print(f"Mock model saved to {model_path}")
    print(f"Preprocessor saved to {preprocessor_path}")
    
    return model_path, preprocessor_path

if __name__ == "__main__":
    create_mock_model()
