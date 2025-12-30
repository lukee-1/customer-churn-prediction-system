"""
Model inference pipeline for customer churn prediction.
"""
import os
import json
import time
import uuid
from datetime import datetime
from typing import Dict, List, Union, Any, Optional
import numpy as np
import pandas as pd
import joblib
import shap
from sklearn.preprocessing import StandardScaler

from ml.data_processing import DataProcessor
from app.core.config import settings
from app.core.logging import get_logger, MLLogger
from app.core.security import hash_input_data, generate_secure_token

logger = get_logger(__name__)
ml_logger = MLLogger()


class ModelInference:
    """
    Handles model inference for churn prediction.
    
    This class provides methods for:
    - Single and batch predictions
    - Model explainability
    - Request tracking
    - Performance monitoring
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to the trained model file
        """
        self.model = None
        self.model_name = None
        self.model_version = None
        self.data_processor = DataProcessor()
        self.feature_names = None
        self.is_loaded = False
        
        # Try to load a model
        if model_path:
            self.load_model(model_path)
        else:
            # Try to load mock model
            mock_model_path = "ml/models/mock_model.joblib"
            if os.path.exists(mock_model_path):
                self.load_model(mock_model_path)
            else:
                logger.warning("No model available. Please train a model first.")
    
    def load_model(self, model_path: str) -> None:
        """
        Load a trained model and preprocessor.
        
        Args:
            model_path: Path to the saved model
        """
        try:
            logger.info(f"Loading model from {model_path}")
            
            # Load model data
            model_data = joblib.load(model_path)
            
            self.model = model_data['model']
            self.model_name = model_data['model_name']
            self.model_version = model_data['model_version']
            self.feature_names = model_data['feature_names']
            
            # Load preprocessor
            if 'mock_model' in model_path:
                preprocessor_path = model_path.replace('mock_model', 'mock_preprocessor')
            else:
                preprocessor_path = model_path.replace('.joblib', '_preprocessor.joblib')
            self.data_processor.load_preprocessor(preprocessor_path)
            
            self.is_loaded = True
            
            logger.info(f"Model loaded successfully: {self.model_name} v{self.model_version}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def predict_single(
        self, 
        input_data: Dict[str, Any],
        include_explanation: bool = True
    ) -> Dict[str, Any]:
        """
        Make a single prediction.
        
        Args:
            input_data: Dictionary of input features
            include_explanation: Whether to include SHAP explanations
            
        Returns:
            Dict[str, Any]: Prediction result
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded")
        
        # Generate request ID
        request_id = generate_secure_token(16)
        start_time = time.time()
        
        try:
            # Validate input
            validated_input = self._validate_input(input_data)
            
            # For mock model, create a simple rule-based prediction
            prediction = self._mock_predict(validated_input)
            probability = self._mock_probability(validated_input, prediction)
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000
            
            # Prepare result
            result = {
                'request_id': request_id,
                'prediction': prediction,
                'probability': probability,
                'probability_class_0': 1 - probability,
                'probability_class_1': probability,
                'model_name': self.model_name,
                'model_version': self.model_version,
                'processing_time_ms': processing_time,
                'timestamp': datetime.now().isoformat()
            }
            
            # Add explanation if requested
            if include_explanation:
                explanation = self._mock_explanation(validated_input, prediction, probability)
                result['explanation'] = explanation
            
            # Log inference
            ml_logger.log_inference(
                request_id=request_id,
                model_version=self.model_version,
                prediction=prediction,
                probability=probability,
                processing_time_ms=processing_time
            )
            
            logger.info(f"Single prediction completed: {request_id}")
            
            return result
            
        except Exception as e:
            logger.error(f"Single prediction failed: {str(e)}")
            raise
    
    def _mock_predict(self, input_data: Dict[str, Any]) -> int:
        """Create a simple rule-based prediction for testing."""
        score = 0
        
        # Risk factors that increase churn probability
        if input_data.get('tenure', 0) < 12:
            score += 2
        if input_data.get('contract') == 'Month-to-month':
            score += 2
        if input_data.get('internet_service') == 'Fiber optic':
            score += 1
        if input_data.get('payment_method') == 'Electronic check':
            score += 1
        if input_data.get('online_security') == 'No':
            score += 1
        if input_data.get('tech_support') == 'No':
            score += 1
        
        # Protective factors that reduce churn probability
        if input_data.get('tenure', 0) > 36:
            score -= 2
        if input_data.get('contract') == 'Two year':
            score -= 2
        if input_data.get('partner') == 'Yes':
            score -= 1
        if input_data.get('dependents') == 'Yes':
            score -= 1
        
        # Predict churn if score >= 2
        return 1 if score >= 2 else 0
    
    def _mock_probability(self, input_data: Dict[str, Any], prediction: int) -> float:
        """Generate a mock probability based on risk factors."""
        base_prob = 0.3  # Base churn rate
        
        # Adjust based on risk factors
        if input_data.get('tenure', 0) < 6:
            base_prob += 0.3
        elif input_data.get('tenure', 0) < 12:
            base_prob += 0.2
        
        if input_data.get('contract') == 'Month-to-month':
            base_prob += 0.2
        elif input_data.get('contract') == 'Two year':
            base_prob -= 0.1
        
        if input_data.get('monthly_charges', 0) > 100:
            base_prob += 0.1
        
        # Ensure probability is between 0 and 1
        probability = max(0.05, min(0.95, base_prob))
        
        # If prediction is 0, reduce probability
        if prediction == 0:
            probability = probability * 0.5
        
        return probability
    
    def _mock_explanation(self, input_data: Dict[str, Any], prediction: int, probability: float) -> Dict[str, Any]:
        """Create a mock explanation for the prediction."""
        explanations = {}
        
        # Top risk factors
        if input_data.get('tenure', 0) < 12:
            explanations['Short tenure (< 12 months)'] = 0.25 if prediction == 1 else -0.15
        
        if input_data.get('contract') == 'Month-to-month':
            explanations['Month-to-month contract'] = 0.20 if prediction == 1 else -0.10
        
        if input_data.get('internet_service') == 'Fiber optic':
            explanations['Fiber optic service'] = 0.15 if prediction == 1 else -0.05
        
        if input_data.get('monthly_charges', 0) > 100:
            explanations['High monthly charges'] = 0.10 if prediction == 1 else -0.05
        
        return {
            'method': 'rule_based',
            'top_features': explanations,
            'base_value': 0.3,
            'prediction_value': probability
        }
    
    def predict_batch(
        self, 
        input_data_list: List[Dict[str, Any]],
        include_explanations: bool = False
    ) -> Dict[str, Any]:
        """
        Make batch predictions.
        
        Args:
            input_data_list: List of input feature dictionaries
            include_explanations: Whether to include SHAP explanations
            
        Returns:
            Dict[str, Any]: Batch prediction results
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded")
        
        # Generate request ID
        request_id = generate_secure_token(16)
        start_time = time.time()
        
        try:
            logger.info(f"Starting batch prediction for {len(input_data_list)} records")
            
            # Validate all inputs
            validated_inputs = []
            for i, input_data in enumerate(input_data_list):
                try:
                    validated_input = self._validate_input(input_data)
                    validated_inputs.append(validated_input)
                except Exception as e:
                    logger.warning(f"Skipping invalid record {i}: {str(e)}")
                    continue
            
            if not validated_inputs:
                raise ValueError("No valid input records found")
            
            # Convert to DataFrame
            df = pd.DataFrame(validated_inputs)
            
            # Preprocess
            X = self.data_processor.transform(df)
            
            # Make predictions
            probabilities = self.model.predict_proba(X)
            predictions = self.model.predict(X)
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000
            
            # Prepare results
            results = []
            for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
                result = {
                    'record_index': i,
                    'prediction': int(pred),
                    'probability': float(prob[1]),
                    'probability_class_0': float(prob[0]),
                    'probability_class_1': float(prob[1]),
                    'timestamp': datetime.now().isoformat()
                }
                
                # Add explanation if requested
                if include_explanations:
                    explanation = self._generate_explanation(X[i], pred, prob[1])
                    result['explanation'] = explanation
                
                results.append(result)
            
            # Prepare batch result
            batch_result = {
                'request_id': request_id,
                'total_records': len(input_data_list),
                'valid_records': len(validated_inputs),
                'invalid_records': len(input_data_list) - len(validated_inputs),
                'results': results,
                'model_name': self.model_name,
                'model_version': self.model_version,
                'processing_time_ms': processing_time,
                'timestamp': datetime.now().isoformat(),
                'summary': self._calculate_batch_summary(results)
            }
            
            # Log inference
            ml_logger.log_inference(
                request_id=request_id,
                model_version=self.model_version,
                prediction=predictions.mean(),
                probability=probabilities[:, 1].mean(),
                processing_time_ms=processing_time
            )
            
            logger.info(f"Batch prediction completed: {request_id}")
            
            return batch_result
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {str(e)}")
            raise
    
    def _validate_input(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and sanitize input data.
        
        Args:
            input_data: Raw input data
            
        Returns:
            Dict[str, Any]: Validated input data
            
        Raises:
            ValueError: If input is invalid
        """
        # Check required fields
        required_features = set(self.data_processor.numerical_features + self.data_processor.categorical_features)
        input_features = set(input_data.keys())
        
        missing_features = required_features - input_features
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        # Validate data types and ranges
        validated_data = {}
        
        for feature in self.data_processor.numerical_features:
            value = input_data[feature]
            try:
                # Convert to float
                validated_data[feature] = float(value)
                
                # Basic range checks (adjust based on your data)
                if feature == 'age' and not (0 <= validated_data[feature] <= 120):
                    raise ValueError(f"Invalid age value: {value}")
                elif feature == 'tenure' and validated_data[feature] < 0:
                    raise ValueError(f"Invalid tenure value: {value}")
                elif feature in ['monthly_charges', 'total_charges'] and validated_data[feature] < 0:
                    raise ValueError(f"Invalid charge value: {value}")
                    
            except (ValueError, TypeError) as e:
                raise ValueError(f"Invalid value for {feature}: {value}")
        
        for feature in self.data_processor.categorical_features:
            value = str(input_data[feature]).strip()
            if not value:
                raise ValueError(f"Empty value for {feature}")
            validated_data[feature] = value
        
        return validated_data
    
    def _generate_explanation(
        self, 
        features: np.ndarray, 
        prediction: int, 
        probability: float
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanation for the prediction.
        
        Args:
            features: Preprocessed feature array
            prediction: Predicted class
            probability: Prediction probability
            
        Returns:
            Dict[str, Any]: Explanation data
        """
        try:
            # Create SHAP explainer
            explainer = shap.TreeExplainer(self.model)
            
            # Calculate SHAP values
            shap_values = explainer.shap_values(features.reshape(1, -1))
            
            # For binary classification, get values for predicted class
            if isinstance(shap_values, list):
                shap_vals = shap_values[prediction][0]
            else:
                shap_vals = shap_values[0]
            
            # Get feature names
            feature_names = self.data_processor.get_feature_names()
            
            # Create feature importance dictionary
            feature_importance = {}
            for name, value in zip(feature_names, shap_vals):
                feature_importance[name] = float(value)
            
            # Sort by absolute importance
            sorted_importance = dict(
                sorted(feature_importance.items(), 
                      key=lambda x: abs(x[1]), 
                      reverse=True)[:10]
            )
            
            explanation = {
                'method': 'shap',
                'top_features': sorted_importance,
                'base_value': float(explainer.expected_value[prediction] 
                                  if isinstance(explainer.expected_value, list) 
                                  else explainer.expected_value),
                'prediction_value': float(probability)
            }
            
            return explanation
            
        except Exception as e:
            logger.warning(f"Failed to generate explanation: {str(e)}")
            return {
                'method': 'none',
                'error': 'Explanation generation failed',
                'top_features': {}
            }
    
    def _calculate_batch_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate summary statistics for batch predictions.
        
        Args:
            results: List of prediction results
            
        Returns:
            Dict[str, Any]: Summary statistics
        """
        predictions = [r['prediction'] for r in results]
        probabilities = [r['probability'] for r in results]
        
        summary = {
            'churn_count': sum(predictions),
            'churn_rate': sum(predictions) / len(predictions),
            'avg_probability': np.mean(probabilities),
            'min_probability': np.min(probabilities),
            'max_probability': np.max(probabilities),
            'median_probability': np.median(probabilities),
            'std_probability': np.std(probabilities)
        }
        
        # Add probability distribution
        prob_bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        prob_distribution = {}
        
        for i in range(len(prob_bins) - 1):
            lower = prob_bins[i]
            upper = prob_bins[i + 1]
            count = sum(1 for p in probabilities if lower <= p < upper)
            prob_distribution[f"{lower}-{upper}"] = count
        
        summary['probability_distribution'] = prob_distribution
        
        return summary
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dict[str, Any]: Model information
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded")
        
        return {
            'model_name': self.model_name,
            'model_version': self.model_version,
            'feature_count': len(self.feature_names),
            'feature_names': self.feature_names,
            'model_type': type(self.model).__name__,
            'is_loaded': self.is_loaded
        }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on the inference service.
        
        Returns:
            Dict[str, Any]: Health check results
        """
        health_status = {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'model_loaded': self.is_loaded,
            'checks': {}
        }
        
        try:
            # Check model availability
            health_status['checks']['model'] = {
                'status': 'pass' if self.is_loaded else 'fail',
                'message': 'Model loaded successfully' if self.is_loaded else 'Model not loaded'
            }
            
            # Check preprocessor
            health_status['checks']['preprocessor'] = {
                'status': 'pass' if self.data_processor.is_fitted else 'fail',
                'message': 'Preprocessor fitted' if self.data_processor.is_fitted else 'Preprocessor not fitted'
            }
            
            # Check feature names
            health_status['checks']['features'] = {
                'status': 'pass' if self.feature_names else 'fail',
                'message': f'{len(self.feature_names) if self.feature_names else 0} features available'
            }
            
            # Overall status
            if any(check['status'] == 'fail' for check in health_status['checks'].values()):
                health_status['status'] = 'unhealthy'
            
        except Exception as e:
            health_status['status'] = 'error'
            health_status['error'] = str(e)
        
        return health_status
    
    def simulate_prediction(
        self, 
        num_samples: int = 100
    ) -> Dict[str, Any]:
        """
        Generate synthetic predictions for testing.
        
        Args:
            num_samples: Number of synthetic samples to generate
            
        Returns:
            Dict[str, Any]: Synthetic prediction results
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded")
        
        # Generate synthetic data
        synthetic_data = []
        for i in range(num_samples):
            sample = {}
            
            # Generate random numerical features
            sample['age'] = np.random.randint(18, 80)
            sample['tenure'] = np.random.randint(0, 72)
            sample['monthly_charges'] = np.random.uniform(20, 200)
            sample['total_charges'] = sample['monthly_charges'] * sample['tenure']
            sample['num_services'] = np.random.randint(1, 8)
            sample['support_tickets'] = np.random.randint(0, 10)
            sample['days_since_last_login'] = np.random.randint(1, 90)
            
            # Generate random categorical features
            sample['gender'] = np.random.choice(['Male', 'Female'])
            sample['senior_citizen'] = np.random.choice(['Yes', 'No'])
            sample['partner'] = np.random.choice(['Yes', 'No'])
            sample['dependents'] = np.random.choice(['Yes', 'No'])
            sample['phone_service'] = np.random.choice(['Yes', 'No'])
            sample['multiple_lines'] = np.random.choice(['Yes', 'No', 'No phone service'])
            sample['internet_service'] = np.random.choice(['DSL', 'Fiber optic', 'No'])
            sample['online_security'] = np.random.choice(['Yes', 'No', 'No internet service'])
            sample['online_backup'] = np.random.choice(['Yes', 'No', 'No internet service'])
            sample['device_protection'] = np.random.choice(['Yes', 'No', 'No internet service'])
            sample['tech_support'] = np.random.choice(['Yes', 'No', 'No internet service'])
            sample['streaming_tv'] = np.random.choice(['Yes', 'No', 'No internet service'])
            sample['streaming_movies'] = np.random.choice(['Yes', 'No', 'No internet service'])
            sample['contract'] = np.random.choice(['Month-to-month', 'One year', 'Two year'])
            sample['paperless_billing'] = np.random.choice(['Yes', 'No'])
            sample['payment_method'] = np.random.choice([
                'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'
            ])
            
            synthetic_data.append(sample)
        
        # Make predictions
        return self.predict_batch(synthetic_data, include_explanations=False)
