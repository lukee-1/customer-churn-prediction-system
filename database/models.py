"""
SQLAlchemy database models.
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from database.db import Base


class User(Base):
    """User model for authentication and authorization."""
    
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(50), default="user")  # admin, user
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    prediction_requests = relationship("PredictionRequest", back_populates="user")


class PredictionRequest(Base):
    """Model to track prediction requests."""
    
    __tablename__ = "prediction_requests"
    
    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(255), unique=True, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)  # nullable for anonymous requests
    input_hash = Column(String(255), nullable=False)  # hash of input data for deduplication
    input_data = Column(Text)  # JSON string of input data
    request_type = Column(String(50), default="single")  # single, batch
    status = Column(String(50), default="pending")  # pending, completed, failed
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)
    
    # Relationships
    user = relationship("User", back_populates="prediction_requests")
    prediction_results = relationship("PredictionResult", back_populates="request")


class PredictionResult(Base):
    """Model to store prediction results."""
    
    __tablename__ = "prediction_results"
    
    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(255), ForeignKey("prediction_requests.request_id"), nullable=False)
    prediction = Column(Integer, nullable=False)  # 0 or 1
    probability = Column(Float, nullable=False)  # 0.0 to 1.0
    explanation = Column(Text)  # JSON string of feature importance
    model_version = Column(String(100), nullable=False)
    processing_time_ms = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    request = relationship("PredictionRequest", back_populates="prediction_results")


class ModelMetadata(Base):
    """Model to store ML model metadata and metrics."""
    
    __tablename__ = "model_metadata"
    
    id = Column(Integer, primary_key=True, index=True)
    model_version = Column(String(100), unique=True, nullable=False)
    model_type = Column(String(100), nullable=False)  # LogisticRegression, RandomForest, XGBoost
    model_path = Column(String(500), nullable=False)
    metrics = Column(Text)  # JSON string of evaluation metrics
    parameters = Column(Text)  # JSON string of hyperparameters
    feature_importance = Column(Text)  # JSON string of feature importance
    training_data_hash = Column(String(255), nullable=False)
    trained_at = Column(DateTime(timezone=True), server_default=func.now())
    is_active = Column(Boolean, default=False)  # whether this model is currently deployed
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class SystemLog(Base):
    """Model to store system logs and audit trail."""
    
    __tablename__ = "system_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    level = Column(String(20), nullable=False)  # INFO, WARNING, ERROR, CRITICAL
    message = Column(Text, nullable=False)
    module = Column(String(100), nullable=False)
    function = Column(String(100), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    request_id = Column(String(255), nullable=True)
    extra_data = Column(Text)  # JSON string of additional context
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    user = relationship("User")
