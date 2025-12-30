"""
Pydantic schemas for API request/response validation.
"""
from datetime import datetime
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field, validator


# Base schemas
class BaseSchema(BaseModel):
    """Base schema with common configuration."""
    
    class Config:
        orm_mode = True
        use_enum_values = True


# Customer data schemas
class CustomerData(BaseModel):
    """Schema for customer input data."""
    
    # Numerical features
    age: float = Field(..., ge=0, le=120, description="Customer age")
    tenure: float = Field(..., ge=0, description="Customer tenure in months")
    monthly_charges: float = Field(..., ge=0, description="Monthly charges amount")
    total_charges: float = Field(..., ge=0, description="Total charges amount")
    num_services: float = Field(..., ge=0, le=8, description="Number of services")
    support_tickets: float = Field(..., ge=0, description="Number of support tickets")
    days_since_last_login: float = Field(..., ge=0, description="Days since last login")
    
    # Categorical features
    gender: str = Field(..., description="Customer gender")
    senior_citizen: str = Field(..., description="Senior citizen status")
    partner: str = Field(..., description="Partner status")
    dependents: str = Field(..., description="Dependents status")
    phone_service: str = Field(..., description="Phone service status")
    multiple_lines: str = Field(..., description="Multiple lines status")
    internet_service: str = Field(..., description="Internet service type")
    online_security: str = Field(..., description="Online security status")
    online_backup: str = Field(..., description="Online backup status")
    device_protection: str = Field(..., description="Device protection status")
    tech_support: str = Field(..., description="Tech support status")
    streaming_tv: str = Field(..., description="Streaming TV status")
    streaming_movies: str = Field(..., description="Streaming movies status")
    contract: str = Field(..., description="Contract type")
    paperless_billing: str = Field(..., description="Paperless billing status")
    payment_method: str = Field(..., description="Payment method")
    
    @validator('gender')
    def validate_gender(cls, v):
        allowed = ['Male', 'Female']
        if v not in allowed:
            raise ValueError(f"Gender must be one of {allowed}")
        return v
    
    @validator('senior_citizen', 'partner', 'dependents', 'phone_service', 
               'paperless_billing')
    def validate_yes_no(cls, v):
        allowed = ['Yes', 'No']
        if v not in allowed:
            raise ValueError(f"Value must be one of {allowed}")
        return v
    
    @validator('multiple_lines')
    def validate_multiple_lines(cls, v):
        allowed = ['Yes', 'No', 'No phone service']
        if v not in allowed:
            raise ValueError(f"Multiple lines must be one of {allowed}")
        return v
    
    @validator('internet_service')
    def validate_internet_service(cls, v):
        allowed = ['DSL', 'Fiber optic', 'No']
        if v not in allowed:
            raise ValueError(f"Internet service must be one of {allowed}")
        return v
    
    @validator('online_security', 'online_backup', 'device_protection', 
               'tech_support', 'streaming_tv', 'streaming_movies')
    def validate_service_status(cls, v):
        allowed = ['Yes', 'No', 'No internet service']
        if v not in allowed:
            raise ValueError(f"Service status must be one of {allowed}")
        return v
    
    @validator('contract')
    def validate_contract(cls, v):
        allowed = ['Month-to-month', 'One year', 'Two year']
        if v not in allowed:
            raise ValueError(f"Contract must be one of {allowed}")
        return v
    
    @validator('payment_method')
    def validate_payment_method(cls, v):
        allowed = [
            'Electronic check', 'Mailed check', 
            'Bank transfer (automatic)', 'Credit card (automatic)'
        ]
        if v not in allowed:
            raise ValueError(f"Payment method must be one of {allowed}")
        return v


# Prediction schemas
class PredictionRequest(BaseModel):
    """Schema for single prediction request."""
    
    customer_data: CustomerData
    include_explanation: bool = Field(default=True, description="Include SHAP explanation")
    
    class Config:
        schema_extra = {
            "example": {
                "customer_data": {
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
                },
                "include_explanation": True
            }
        }


class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction request."""
    
    customers: List[CustomerData] = Field(..., min_items=1, max_items=1000, 
                                          description="List of customer data")
    include_explanations: bool = Field(default=False, description="Include SHAP explanations")
    
    @validator('customers')
    def validate_customers_length(cls, v):
        if len(v) > 1000:
            raise ValueError("Maximum 1000 customers allowed per batch")
        return v


class FeatureImportance(BaseModel):
    """Schema for feature importance data."""
    
    feature: str = Field(..., description="Feature name")
    importance: float = Field(..., description="Importance score")
    direction: str = Field(..., description="Direction of impact (positive/negative)")


class Explanation(BaseModel):
    """Schema for prediction explanation."""
    
    method: str = Field(..., description="Explanation method")
    top_features: Dict[str, float] = Field(..., description="Top features and their importance")
    base_value: float = Field(..., description="Base prediction value")
    prediction_value: float = Field(..., description="Final prediction value")


class PredictionResponse(BaseModel):
    """Schema for single prediction response."""
    
    request_id: str = Field(..., description="Unique request identifier")
    prediction: int = Field(..., description="Predicted class (0 or 1)")
    probability: float = Field(..., ge=0, le=1, description="Churn probability")
    probability_class_0: float = Field(..., ge=0, le=1, description="Probability of class 0")
    probability_class_1: float = Field(..., ge=0, le=1, description="Probability of class 1")
    model_name: str = Field(..., description="Model name")
    model_version: str = Field(..., description="Model version")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    timestamp: str = Field(..., description="Prediction timestamp")
    explanation: Optional[Explanation] = Field(None, description="Prediction explanation")
    
    class Config:
        schema_extra = {
            "example": {
                "request_id": "abc123def456",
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
                    "top_features": {
                        "contract_Month-to-month": 0.23,
                        "internet_service_Fiber optic": 0.18,
                        "tenure": -0.15
                    },
                    "base_value": 0.32,
                    "prediction_value": 0.78
                }
            }
        }


class BatchPredictionResponse(BaseModel):
    """Schema for batch prediction response."""
    
    request_id: str = Field(..., description="Unique request identifier")
    total_records: int = Field(..., description="Total number of records")
    valid_records: int = Field(..., description="Number of valid records")
    invalid_records: int = Field(..., description="Number of invalid records")
    results: List[PredictionResponse] = Field(..., description="Prediction results")
    model_name: str = Field(..., description="Model name")
    model_version: str = Field(..., description="Model version")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")
    timestamp: str = Field(..., description="Prediction timestamp")
    summary: Dict[str, Any] = Field(..., description="Batch summary statistics")


# Model info schemas
class ModelInfo(BaseModel):
    """Schema for model information."""
    
    model_name: str = Field(..., description="Model name")
    model_version: str = Field(..., description="Model version")
    model_type: str = Field(..., description="Model type")
    feature_count: int = Field(..., description="Number of features")
    feature_names: List[str] = Field(..., description="Feature names")
    is_loaded: bool = Field(..., description="Model loaded status")
    trained_at: Optional[str] = Field(None, description="Model training timestamp")


class HealthCheck(BaseModel):
    """Schema for health check response."""
    
    status: str = Field(..., description="Health status")
    timestamp: str = Field(..., description="Check timestamp")
    model_loaded: bool = Field(..., description="Model loaded status")
    checks: Dict[str, Dict[str, str]] = Field(..., description="Detailed check results")
    error: Optional[str] = Field(None, description="Error message if any")


# Error schemas
class ErrorDetail(BaseModel):
    """Schema for error details."""
    
    code: str = Field(..., description="Error code")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")


class ErrorResponse(BaseModel):
    """Schema for error response."""
    
    error: ErrorDetail = Field(..., description="Error details")
    timestamp: str = Field(..., description="Error timestamp")
    request_id: Optional[str] = Field(None, description="Request ID if available")


# User schemas (for future authentication)
class UserBase(BaseModel):
    """Base user schema."""
    
    email: str = Field(..., description="User email")
    role: str = Field(default="user", description="User role")


class UserCreate(UserBase):
    """Schema for user creation."""
    
    password: str = Field(..., min_length=8, description="User password")
    
    @validator('email')
    def validate_email(cls, v):
        import re
        email_regex = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(email_regex, v):
            raise ValueError("Invalid email format")
        return v


class UserResponse(UserBase):
    """Schema for user response."""
    
    id: int = Field(..., description="User ID")
    is_active: bool = Field(..., description="User active status")
    created_at: datetime = Field(..., description="User creation timestamp")


# API metadata schemas
class APIInfo(BaseModel):
    """Schema for API information."""
    
    name: str = Field(..., description="API name")
    version: str = Field(..., description="API version")
    description: str = Field(..., description="API description")
    endpoints: List[str] = Field(..., description="Available endpoints")
    documentation: str = Field(..., description="Documentation URL")


# Statistics schemas
class PredictionStats(BaseModel):
    """Schema for prediction statistics."""
    
    total_predictions: int = Field(..., description="Total predictions made")
    churn_predictions: int = Field(..., description="Number of churn predictions")
    avg_probability: float = Field(..., description="Average churn probability")
    model_performance: Dict[str, float] = Field(..., description="Model performance metrics")


class SystemStats(BaseModel):
    """Schema for system statistics."""
    
    uptime: str = Field(..., description="System uptime")
    memory_usage: float = Field(..., description="Memory usage percentage")
    cpu_usage: float = Field(..., description="CPU usage percentage")
    active_requests: int = Field(..., description="Number of active requests")
    total_requests: int = Field(..., description="Total requests processed")
