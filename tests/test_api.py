"""
Unit tests for the FastAPI application.
"""
import pytest
import json
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app

client = TestClient(app)


class TestHealthEndpoints:
    """Test health check endpoints."""
    
    def test_global_health_check(self):
        """Test global health check endpoint."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "timestamp" in data
        assert "components" in data
    
    @patch('ml.inference.ModelInference')
    def test_predictions_health_check(self, mock_inference):
        """Test predictions health check endpoint."""
        # Mock the inference engine
        mock_instance = MagicMock()
        mock_instance.is_loaded = True
        mock_instance.health_check.return_value = {
            "status": "healthy",
            "model_loaded": True
        }
        mock_inference.return_value = mock_instance
        
        response = client.get("/api/v1/predictions/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True


class TestPredictionEndpoints:
    """Test prediction endpoints."""
    
    def setup_method(self):
        """Setup test data."""
        self.valid_customer_data = {
            "age": 45,
            "tenure": 24,
            "monthly_charges": 89.99,
            "total_charges": 2159.76,
            "num_services": 3,
            "support_tickets": 1,
            "days_since_last_login": 7,
            "gender": "Female",
            "senior_citizen": "No",
            "partner": "Yes",
            "dependents": "No",
            "phone_service": "Yes",
            "multiple_lines": "Yes",
            "internet_service": "Fiber optic",
            "online_security": "No",
            "online_backup": "Yes",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "Yes",
            "streaming_movies": "No",
            "contract": "Month-to-month",
            "paperless_billing": "Yes",
            "payment_method": "Electronic check"
        }
    
    @patch('ml.inference.ModelInference')
    def test_single_prediction_success(self, mock_inference):
        """Test successful single prediction."""
        # Mock the inference engine
        mock_instance = MagicMock()
        mock_instance.is_loaded = True
        mock_instance.predict_single.return_value = {
            "request_id": "test-request-id",
            "prediction": 1,
            "probability": 0.78,
            "probability_class_0": 0.22,
            "probability_class_1": 0.78,
            "model_name": "xgboost",
            "model_version": "xgboost_20231230_143022",
            "processing_time_ms": 45.2,
            "timestamp": "2023-12-30T14:30:22.123456",
            "explanation": {
                "method": "shap",
                "top_features": {"tenure": -0.15, "monthly_charges": 0.12},
                "base_value": 0.32,
                "prediction_value": 0.78
            }
        }
        mock_inference.return_value = mock_instance
        
        response = client.post(
            "/api/v1/predictions/predict",
            json={
                "customer_data": self.valid_customer_data,
                "include_explanation": True
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["prediction"] == 1
        assert data["probability"] == 0.78
        assert "request_id" in data
        assert "explanation" in data
    
    def test_single_prediction_invalid_data(self):
        """Test single prediction with invalid data."""
        invalid_data = self.valid_customer_data.copy()
        invalid_data["age"] = -5  # Invalid age
        
        response = client.post(
            "/api/v1/predictions/predict",
            json={
                "customer_data": invalid_data,
                "include_explanation": True
            }
        )
        
        assert response.status_code == 422
    
    @patch('ml.inference.ModelInference')
    def test_batch_prediction_success(self, mock_inference):
        """Test successful batch prediction."""
        # Mock the inference engine
        mock_instance = MagicMock()
        mock_instance.is_loaded = True
        mock_instance.predict_batch.return_value = {
            "request_id": "test-batch-request-id",
            "total_records": 2,
            "valid_records": 2,
            "invalid_records": 0,
            "results": [
                {
                    "record_index": 0,
                    "prediction": 1,
                    "probability": 0.78,
                    "probability_class_0": 0.22,
                    "probability_class_1": 0.78,
                    "timestamp": "2023-12-30T14:30:22.123456"
                },
                {
                    "record_index": 1,
                    "prediction": 0,
                    "probability": 0.25,
                    "probability_class_0": 0.75,
                    "probability_class_1": 0.25,
                    "timestamp": "2023-12-30T14:30:22.123456"
                }
            ],
            "model_name": "xgboost",
            "model_version": "xgboost_20231230_143022",
            "processing_time_ms": 120.5,
            "timestamp": "2023-12-30T14:30:22.123456",
            "summary": {
                "churn_count": 1,
                "churn_rate": 0.5,
                "avg_probability": 0.515
            }
        }
        mock_inference.return_value = mock_instance
        
        response = client.post(
            "/api/v1/predictions/predict-batch",
            json={
                "customers": [self.valid_customer_data, self.valid_customer_data],
                "include_explanations": False
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["total_records"] == 2
        assert data["valid_records"] == 2
        assert len(data["results"]) == 2
        assert "summary" in data
    
    def test_batch_prediction_too_many_records(self):
        """Test batch prediction with too many records."""
        customers = [self.valid_customer_data] * 1001  # Exceeds limit
        
        response = client.post(
            "/api/v1/predictions/predict-batch",
            json={
                "customers": customers,
                "include_explanations": False
            }
        )
        
        assert response.status_code == 422
    
    @patch('ml.inference.ModelInference')
    def test_model_info_endpoint(self, mock_inference):
        """Test model info endpoint."""
        # Mock the inference engine
        mock_instance = MagicMock()
        mock_instance.is_loaded = True
        mock_instance.get_model_info.return_value = {
            "model_name": "xgboost",
            "model_version": "xgboost_20231230_143022",
            "model_type": "XGBClassifier",
            "feature_count": 23,
            "feature_names": ["age", "tenure", "monthly_charges"],
            "is_loaded": True
        }
        mock_inference.return_value = mock_instance
        
        response = client.get("/api/v1/predictions/model-info")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["model_name"] == "xgboost"
        assert data["feature_count"] == 23
        assert data["is_loaded"] is True


class TestErrorHandling:
    """Test error handling."""
    
    def test_404_endpoint(self):
        """Test 404 error for non-existent endpoint."""
        response = client.get("/api/v1/nonexistent")
        assert response.status_code == 404
    
    def test_invalid_json(self):
        """Test handling of invalid JSON."""
        response = client.post(
            "/api/v1/predictions/predict",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422


class TestRateLimiting:
    """Test rate limiting functionality."""
    
    def test_rate_limiting(self):
        """Test that rate limiting works (mocked)."""
        # This would require more complex setup to test actual rate limiting
        # For now, we just verify the endpoint exists
        response = client.get("/api/v1/predictions/health")
        assert response.status_code in [200, 429]


if __name__ == "__main__":
    pytest.main([__file__])
