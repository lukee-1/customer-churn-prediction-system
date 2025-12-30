"""
Unit tests for ML pipeline components.
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
from sklearn.datasets import make_classification

from ml.data_processing import DataProcessor
from ml.train import ModelTrainer
from ml.inference import ModelInference


class TestDataProcessor:
    """Test data processing functionality."""
    
    def setup_method(self):
        """Setup test data."""
        self.processor = DataProcessor()
        
        # Generate sample data
        np.random.seed(42)
        n_samples = 1000
        
        # Numerical features
        self.numerical_data = {
            'age': np.random.randint(18, 80, n_samples),
            'tenure': np.random.randint(0, 72, n_samples),
            'monthly_charges': np.random.uniform(20, 200, n_samples),
            'total_charges': np.random.uniform(0, 10000, n_samples),
            'num_services': np.random.randint(1, 8, n_samples),
            'support_tickets': np.random.randint(0, 10, n_samples),
            'days_since_last_login': np.random.randint(1, 90, n_samples)
        }
        
        # Categorical features
        self.categorical_data = {
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'senior_citizen': np.random.choice(['Yes', 'No'], n_samples),
            'partner': np.random.choice(['Yes', 'No'], n_samples),
            'dependents': np.random.choice(['Yes', 'No'], n_samples),
            'phone_service': np.random.choice(['Yes', 'No'], n_samples),
            'multiple_lines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
            'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
            'online_security': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
            'paperless_billing': np.random.choice(['Yes', 'No'], n_samples),
            'payment_method': np.random.choice([
                'Electronic check', 'Mailed check', 
                'Bank transfer (automatic)', 'Credit card (automatic)'
            ], n_samples)
        }
        
        # Target variable
        churn_prob = (
            (self.numerical_data['tenure'] < 12) * 0.3 +
            (self.categorical_data['contract'] == 'Month-to-month') * 0.2 +
            np.random.normal(0, 0.1, n_samples)
        )
        
        self.target = (churn_prob > 0.15).astype(int)
        
        # Combine into DataFrame
        self.df = pd.DataFrame({**self.numerical_data, **self.categorical_data, 'churn': self.target})
    
    def test_validate_data_schema(self):
        """Test data schema validation."""
        # Valid data should pass
        assert self.processor.validate_data_schema(self.df) is True
        
        # Missing columns should fail
        invalid_df = self.df.drop(['age'], axis=1)
        with pytest.raises(ValueError):
            self.processor.validate_data_schema(invalid_df)
    
    def test_detect_outliers(self):
        """Test outlier detection."""
        outliers = self.processor.detect_outliers(self.df)
        
        assert isinstance(outliers, dict)
        assert all(feature in outliers for feature in self.processor.numerical_features)
        assert all(isinstance(indices, list) for indices in outliers.values())
    
    def test_handle_outliers(self):
        """Test outlier handling."""
        # Test clipping method
        df_clean = self.processor.handle_outliers(self.df, method='clip')
        assert len(df_clean) == len(self.df)
        
        # Test removal method
        df_clean = self.processor.handle_outliers(self.df, method='remove')
        assert len(df_clean) <= len(self.df)
    
    def test_feature_engineering(self):
        """Test feature engineering."""
        df_engineered = self.processor.engineer_features(self.df)
        
        # Check if new features were added
        assert 'avg_monthly_charges' in df_engineered.columns
        assert 'service_usage_ratio' in df_engineered.columns
        assert 'high_value_customer' in df_engineered.columns
        assert 'loyalty_segment' in df_engineered.columns
    
    def test_fit_transform(self):
        """Test fitting and transforming data."""
        # Fit and transform
        X_transformed = self.processor.fit_transform(self.df)
        
        assert isinstance(X_transformed, np.ndarray)
        assert X_transformed.shape[0] == len(self.df)
        assert self.processor.is_loaded is True
        
        # Get feature names
        feature_names = self.processor.get_feature_names()
        assert isinstance(feature_names, list)
        assert len(feature_names) == X_transformed.shape[1]
    
    def test_transform_without_fit(self):
        """Test transforming without fitting first."""
        with pytest.raises(ValueError):
            self.processor.transform(self.df)


class TestModelTrainer:
    """Test model training functionality."""
    
    def setup_method(self):
        """Setup test data and trainer."""
        self.trainer = ModelTrainer()
        
        # Generate sample data
        X, y = make_classification(
            n_samples=1000,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42
        )
        
        # Split data
        split = int(0.8 * len(X))
        self.X_train = X[:split]
        self.X_test = X[split:]
        self.y_train = y[:split]
        self.y_test = y[split:]
    
    @patch('mlflow.start_run')
    @patch('mlflow.log_params')
    @patch('mlflow.log_metrics')
    @patch('mlflow.sklearn.log_model')
    def test_train_model(self, mock_log_model, mock_log_metrics, mock_log_params, mock_start_run):
        """Test training a single model."""
        # Mock MLflow context manager
        mock_start_run.return_value.__enter__ = MagicMock()
        mock_start_run.return_value.__exit__ = MagicMock()
        
        # Train model
        metrics = self.trainer.train_model('logistic_regression', self.X_train, self.y_train)
        
        assert isinstance(metrics, dict)
        assert 'accuracy' in metrics
        assert 'roc_auc' in metrics
        assert 'training_time' in metrics
        assert 'logistic_regression' in self.trainer.models
    
    @patch('mlflow.start_run')
    @patch('mlflow.log_params')
    @patch('mlflow.log_metrics')
    @patch('mlflow.sklearn.log_model')
    def test_train_all_models(self, mock_log_model, mock_log_metrics, mock_log_params, mock_start_run):
        """Test training all models."""
        # Mock MLflow context manager
        mock_start_run.return_value.__enter__ = MagicMock()
        mock_start_run.return_value.__exit__ = MagicMock()
        
        # Train all models
        results = self.trainer.train_all_models(self.X_train, self.y_train)
        
        assert isinstance(results, dict)
        assert len(results) == 3  # Three models
        assert self.trainer.best_model is not None
        assert self.trainer.best_model_name is not None
    
    def test_select_best_model(self):
        """Test best model selection."""
        # Mock training results
        results = {
            'logistic_regression': {'roc_auc': 0.8, 'val_roc_auc': 0.82},
            'random_forest': {'roc_auc': 0.85, 'val_roc_auc': 0.83},
            'xgboost': {'roc_auc': 0.87, 'val_roc_auc': 0.86}
        }
        
        self.trainer._select_best_model(results)
        
        assert self.trainer.best_model_name == 'xgboost'
        assert self.trainer.best_model_metrics == results['xgboost']


class TestModelInference:
    """Test model inference functionality."""
    
    def setup_method(self):
        """Setup test data and inference engine."""
        # Create sample customer data
        self.customer_data = {
            'age': 45,
            'tenure': 24,
            'monthly_charges': 89.99,
            'total_charges': 2159.76,
            'num_services': 3,
            'support_tickets': 1,
            'days_since_last_login': 7,
            'gender': 'Female',
            'senior_citizen': 'No',
            'partner': 'Yes',
            'dependents': 'No',
            'phone_service': 'Yes',
            'multiple_lines': 'Yes',
            'internet_service': 'Fiber optic',
            'online_security': 'No',
            'online_backup': 'Yes',
            'device_protection': 'No',
            'tech_support': 'No',
            'streaming_tv': 'Yes',
            'streaming_movies': 'No',
            'contract': 'Month-to-month',
            'paperless_billing': 'Yes',
            'payment_method': 'Electronic check'
        }
    
    @patch('joblib.load')
    def test_load_model(self, mock_joblib_load):
        """Test model loading."""
        # Mock model data
        mock_model_data = {
            'model': MagicMock(),
            'model_name': 'xgboost',
            'model_version': 'xgboost_20231230_143022',
            'feature_names': ['age', 'tenure', 'monthly_charges'],
            'metrics': {'roc_auc': 0.87}
        }
        mock_joblib_load.return_value = mock_model_data
        
        # Mock preprocessor loading
        with patch.object(DataProcessor, 'load_preprocessor'):
            inference = ModelInference()
            inference.load_model('test_model.joblib')
            
            assert inference.is_loaded is True
            assert inference.model_name == 'xgboost'
            assert inference.model_version == 'xgboost_20231230_143022'
    
    def test_predict_single_without_model(self):
        """Test single prediction without loaded model."""
        inference = ModelInference()
        
        with pytest.raises(ValueError, match="Model not loaded"):
            inference.predict_single(self.customer_data)
    
    @patch('joblib.load')
    def test_predict_single_success(self, mock_joblib_load):
        """Test successful single prediction."""
        # Mock model and preprocessor
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.22, 0.78]])
        mock_model.predict.return_value = np.array([1])
        
        mock_model_data = {
            'model': mock_model,
            'model_name': 'xgboost',
            'model_version': 'xgboost_20231230_143022',
            'feature_names': ['age', 'tenure', 'monthly_charges'],
            'metrics': {'roc_auc': 0.87}
        }
        mock_joblib_load.return_value = mock_model_data
        
        with patch.object(DataProcessor, 'load_preprocessor'), \
             patch.object(DataProcessor, 'transform', return_value=np.array([[1, 2, 3]])):
            
            inference = ModelInference()
            inference.load_model('test_model.joblib')
            
            result = inference.predict_single(self.customer_data)
            
            assert result['prediction'] == 1
            assert result['probability'] == 0.78
            assert 'request_id' in result
            assert 'processing_time_ms' in result
    
    @patch('joblib.load')
    def test_predict_batch_success(self, mock_joblib_load):
        """Test successful batch prediction."""
        # Mock model and preprocessor
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.22, 0.78], [0.75, 0.25]])
        mock_model.predict.return_value = np.array([1, 0])
        
        mock_model_data = {
            'model': mock_model,
            'model_name': 'xgboost',
            'model_version': 'xgboost_20231230_143022',
            'feature_names': ['age', 'tenure', 'monthly_charges'],
            'metrics': {'roc_auc': 0.87}
        }
        mock_joblib_load.return_value = mock_model_data
        
        with patch.object(DataProcessor, 'load_preprocessor'), \
             patch.object(DataProcessor, 'transform', return_value=np.array([[1, 2, 3], [4, 5, 6]])):
            
            inference = ModelInference()
            inference.load_model('test_model.joblib')
            
            result = inference.predict_batch([self.customer_data, self.customer_data])
            
            assert result['total_records'] == 2
            assert result['valid_records'] == 2
            assert len(result['results']) == 2
            assert 'summary' in result
    
    def test_validate_input(self):
        """Test input validation."""
        inference = ModelInference()
        
        # Valid input should pass
        validated = inference._validate_input(self.customer_data)
        assert isinstance(validated, dict)
        
        # Invalid age should fail
        invalid_data = self.customer_data.copy()
        invalid_data['age'] = -5
        with pytest.raises(ValueError):
            inference._validate_input(invalid_data)
        
        # Missing field should fail
        invalid_data = self.customer_data.copy()
        del invalid_data['age']
        with pytest.raises(ValueError):
            inference._validate_input(invalid_data)


if __name__ == "__main__":
    pytest.main([__file__])
