"""
API endpoints for customer churn prediction.
"""
import time
from typing import Dict, Any, List
from fastapi import APIRouter, HTTPException, Depends, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.schemas.prediction import (
    PredictionRequest, PredictionResponse, BatchPredictionRequest, 
    BatchPredictionResponse, ModelInfo, HealthCheck
)
from app.core.config import settings
from app.core.logging import get_logger, SecurityLogger
from app.core.security import hash_input_data, sanitize_input
from database.db import get_db
from database.models import PredictionRequest as DBPredictionRequest, PredictionResult
from ml.inference import ModelInference

logger = get_logger(__name__)
security_logger = SecurityLogger()

# Initialize router
router = APIRouter()

# Initialize model inference
model_inference = ModelInference()

# Rate limiting storage (simplified - use Redis in production)
rate_limit_store = {}


def get_client_ip(request: Request) -> str:
    """Get client IP address from request."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host


def check_rate_limit(client_ip: str, endpoint: str) -> bool:
    """
    Simple rate limiting implementation.
    
    Args:
        client_ip: Client IP address
        endpoint: API endpoint
        
    Returns:
        bool: True if request is allowed
    """
    current_time = time.time()
    window_start = current_time - 60  # 1-minute window
    
    # Clean old entries
    global rate_limit_store
    rate_limit_store = {
        k: v for k, v in rate_limit_store.items() 
        if v > window_start
    }
    
    # Check current rate
    key = f"{client_ip}:{endpoint}"
    current_requests = len([
        timestamp for timestamp in rate_limit_store.values() 
        if timestamp > window_start
    ])
    
    if current_requests >= settings.RATE_LIMIT_PER_MINUTE:
        return False
    
    # Record this request
    rate_limit_store[key] = current_time
    return True


@router.post("/predict", response_model=PredictionResponse, status_code=200)
async def predict_single(
    request: PredictionRequest,
    http_request: Request,
    db: Session = Depends(get_db)
) -> PredictionResponse:
    """
    Make a single churn prediction.
    
    Args:
        request: Prediction request with customer data
        http_request: HTTP request object
        db: Database session
        
    Returns:
        PredictionResponse: Prediction result
        
    Raises:
        HTTPException: If request is invalid or rate limited
    """
    client_ip = get_client_ip(http_request)
    endpoint = "/predict"
    
    # Rate limiting
    if not check_rate_limit(client_ip, endpoint):
        security_logger.log_suspicious_request(
            endpoint=endpoint,
            reason="Rate limit exceeded",
            ip_address=client_ip
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded"
        )
    
    try:
        logger.info(f"Single prediction request from {client_ip}")
        
        # Validate and sanitize input
        input_data = request.customer_data.dict()
        input_hash = hash_input_data(input_data)
        
        # Make prediction
        result = model_inference.predict_single(
            input_data=input_data,
            include_explanation=request.include_explanation
        )
        
        # Store in database
        db_request = DBPredictionRequest(
            request_id=result['request_id'],
            input_hash=input_hash,
            input_data=str(input_data),
            request_type="single",
            status="completed"
        )
        db.add(db_request)
        
        db_result = PredictionResult(
            request_id=result['request_id'],
            prediction=result['prediction'],
            probability=result['probability'],
            explanation=str(result.get('explanation')),
            model_version=result['model_version'],
            processing_time_ms=result['processing_time_ms']
        )
        db.add(db_result)
        db.commit()
        
        # Log security event
        security_logger.log_prediction_request(
            request_id=result['request_id'],
            input_hash=input_hash
        )
        
        return PredictionResponse(**result)
        
    except ValueError as e:
        logger.warning(f"Validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid input: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction service unavailable"
        )


@router.post("/predict-batch", response_model=BatchPredictionResponse, status_code=200)
async def predict_batch(
    request: BatchPredictionRequest,
    http_request: Request,
    db: Session = Depends(get_db)
) -> BatchPredictionResponse:
    """
    Make batch churn predictions.
    
    Args:
        request: Batch prediction request with customer data list
        http_request: HTTP request object
        db: Database session
        
    Returns:
        BatchPredictionResponse: Batch prediction results
        
    Raises:
        HTTPException: If request is invalid or rate limited
    """
    client_ip = get_client_ip(http_request)
    endpoint = "/predict-batch"
    
    # Rate limiting for batch requests (more restrictive)
    if not check_rate_limit(client_ip, endpoint):
        security_logger.log_suspicious_request(
            endpoint=endpoint,
            reason="Batch rate limit exceeded",
            ip_address=client_ip
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Batch rate limit exceeded"
        )
    
    try:
        logger.info(f"Batch prediction request from {client_ip}: {len(request.customers)} records")
        
        # Convert to list of dictionaries
        input_data_list = [customer.dict() for customer in request.customers]
        
        # Make batch prediction
        result = model_inference.predict_batch(
            input_data_list=input_data_list,
            include_explanations=request.include_explanations
        )
        
        # Store in database
        input_hash = hash_input_data(input_data_list)
        
        db_request = DBPredictionRequest(
            request_id=result['request_id'],
            input_hash=input_hash,
            input_data=str(input_data_list)[:1000],  # Truncate for storage
            request_type="batch",
            status="completed"
        )
        db.add(db_request)
        
        # Store batch results (simplified - store summary only)
        db_result = PredictionResult(
            request_id=result['request_id'],
            prediction=int(result['summary']['churn_count'] > 0),
            probability=result['summary']['avg_probability'],
            explanation=str(result['summary']),
            model_version=result['model_version'],
            processing_time_ms=result['processing_time_ms']
        )
        db.add(db_result)
        db.commit()
        
        # Log security event
        security_logger.log_prediction_request(
            request_id=result['request_id'],
            input_hash=input_hash
        )
        
        return BatchPredictionResponse(**result)
        
    except ValueError as e:
        logger.warning(f"Batch validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid batch input: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch prediction service unavailable"
        )


@router.get("/model-info", response_model=ModelInfo, status_code=200)
async def get_model_info(http_request: Request) -> ModelInfo:
    """
    Get information about the loaded model.
    
    Args:
        http_request: HTTP request object
        
    Returns:
        ModelInfo: Model information
        
    Raises:
        HTTPException: If model is not loaded
    """
    try:
        model_info = model_inference.get_model_info()
        return ModelInfo(**model_info)
        
    except ValueError as e:
        logger.error(f"Model info error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not available"
        )
    except Exception as e:
        logger.error(f"Unexpected error getting model info: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Service unavailable"
        )


@router.get("/health", response_model=HealthCheck, status_code=200)
async def health_check() -> HealthCheck:
    """
    Perform health check on the prediction service.
    
    Returns:
        HealthCheck: Health check results
    """
    try:
        health_status = model_inference.health_check()
        return HealthCheck(**health_status)
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthCheck(
            status="error",
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            model_loaded=False,
            checks={},
            error=str(e)
        )


@router.get("/stats", status_code=200)
async def get_prediction_stats(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Get prediction statistics.
    
    Args:
        db: Database session
        
    Returns:
        Dict[str, Any]: Prediction statistics
    """
    try:
        # Get total predictions
        total_predictions = db.query(PredictionResult).count()
        
        if total_predictions == 0:
            # Return default stats when no predictions exist
            return {
                "total_predictions": 0,
                "churn_predictions": 0,
                "churn_rate": 0.0,
                "avg_probability": 0.0,
                "recent_predictions_24h": 0,
                "model_version": model_inference.model_version if model_inference.is_loaded else None
            }
        
        # Get churn predictions
        churn_predictions = db.query(PredictionResult).filter(
            PredictionResult.prediction == 1
        ).count()
        
        # Get average probability
        avg_probability = db.query(PredictionResult).with_entities(
            func.avg(PredictionResult.probability)
        ).scalar() or 0.0
        
        # Get recent predictions (last 24 hours)
        from datetime import datetime, timedelta
        yesterday = datetime.utcnow() - timedelta(days=1)
        recent_predictions = db.query(PredictionResult).filter(
            PredictionResult.created_at >= yesterday
        ).count()
        
        stats = {
            "total_predictions": total_predictions,
            "churn_predictions": churn_predictions,
            "churn_rate": churn_predictions / max(total_predictions, 1),
            "avg_probability": float(avg_probability),
            "recent_predictions_24h": recent_predictions,
            "model_version": model_inference.model_version if model_inference.is_loaded else None
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Stats retrieval failed: {str(e)}")
        # Return default stats on error
        return {
            "total_predictions": 0,
            "churn_predictions": 0,
            "churn_rate": 0.0,
            "avg_probability": 0.0,
            "recent_predictions_24h": 0,
            "model_version": model_inference.model_version if model_inference.is_loaded else None,
            "error": "Statistics temporarily unavailable"
        }


@router.post("/simulate", status_code=200)
async def simulate_predictions(
    num_samples: int = 100,
    http_request: Request = None
) -> Dict[str, Any]:
    """
    Generate synthetic predictions for testing.
    
    Args:
        num_samples: Number of synthetic samples to generate
        http_request: HTTP request object
        
    Returns:
        Dict[str, Any]: Simulation results
        
    Raises:
        HTTPException: If simulation fails
    """
    client_ip = get_client_ip(http_request) if http_request else "unknown"
    
    try:
        logger.info(f"Simulation request from {client_ip}: {num_samples} samples")
        
        # Validate input
        if num_samples < 1 or num_samples > 1000:
            raise ValueError("Number of samples must be between 1 and 1000")
        
        # Generate simulation
        result = model_inference.simulate_prediction(num_samples=num_samples)
        
        return {
            "simulation_id": result['request_id'],
            "num_samples": num_samples,
            "summary": result['summary'],
            "model_info": {
                "name": result['model_name'],
                "version": result['model_version']
            },
            "timestamp": result['timestamp']
        }
        
    except ValueError as e:
        logger.warning(f"Simulation validation error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Simulation failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Simulation service unavailable"
        )


# Exception handlers moved to main app
