"""
Main FastAPI application.
"""
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func

from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.api.predictions import router as predictions_router
from database.db import create_tables
from database.models import PredictionResult

# Configure logging
configure_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting Customer Churn Prediction API")
    
    try:
        # Create database tables
        create_tables()
        logger.info("Database tables created/verified")
        
        # Load ML model (will be loaded on first use)
        logger.info("Application startup completed")
        
        yield
        
    except Exception as e:
        logger.error(f"Startup failed: {str(e)}")
        raise
    
    # Shutdown
    logger.info("Shutting down Customer Churn Prediction API")


# Create FastAPI application
app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Production-grade Customer Churn Prediction API with ML model serving",
    version="1.0.0",
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests."""
    start_time = time.time()
    
    # Log request
    logger.info(
        "request_started",
        method=request.method,
        url=str(request.url),
        client_ip=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent")
    )
    
    # Process request
    response = await call_next(request)
    
    # Calculate processing time
    process_time = time.time() - start_time
    
    # Log response
    logger.info(
        "request_completed",
        method=request.method,
        url=str(request.url),
        status_code=response.status_code,
        processing_time_ms=process_time * 1000
    )
    
    # Add processing time header
    response.headers["X-Process-Time"] = str(process_time)
    
    return response


# Security headers middleware
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Add security headers to responses."""
    response = await call_next(request)
    
    # Add security headers
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    
    # Remove server header
    if "server" in response.headers:
        del response.headers["server"]
    
    return response


# Include API routers
app.include_router(
    predictions_router,
    prefix=f"{settings.API_V1_STR}/predictions",
    tags=["predictions"]
)


# Root endpoint
@app.get("/", status_code=200)
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.PROJECT_NAME,
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs" if settings.DEBUG else "Documentation disabled in production",
        "health": f"{settings.API_V1_STR}/predictions/health",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
    }


# API info endpoint
@app.get(f"{settings.API_V1_STR}/info", status_code=200)
async def api_info():
    """Get API information and available endpoints."""
    return {
        "name": settings.PROJECT_NAME,
        "version": "1.0.0",
        "description": "Production-grade Customer Churn Prediction API",
        "endpoints": {
            "predictions": {
                "single": f"{settings.API_V1_STR}/predictions/predict",
                "batch": f"{settings.API_V1_STR}/predictions/predict-batch",
                "model_info": f"{settings.API_V1_STR}/predictions/model-info",
                "health": f"{settings.API_V1_STR}/predictions/health",
                "stats": f"{settings.API_V1_STR}/predictions/stats",
                "simulate": f"{settings.API_V1_STR}/predictions/simulate"
            }
        },
        "documentation": "/docs" if settings.DEBUG else "Disabled in production",
        "rate_limit": f"{settings.RATE_LIMIT_PER_MINUTE} requests/minute",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
    }


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle unhandled exceptions."""
    logger.error(
        "unhandled_exception",
        method=request.method,
        url=str(request.url),
        error=str(exc),
        exc_info=True
    )
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred",
                "type": "system_error"
            },
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "request_id": None
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": f"HTTP_{exc.status_code}",
                "message": exc.detail,
                "type": "http_error"
            },
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "path": str(request.url.path)
        }
    )


# Health check endpoint (global)
@app.get(f"{settings.API_V1_STR}/health", status_code=200)
async def global_health_check():
    """Global health check endpoint."""
    try:
        from ml.inference import ModelInference
        model_inference = ModelInference()
        
        if model_inference.is_loaded:
            model_health = model_inference.health_check()
            overall_status = "healthy" if model_health["status"] == "healthy" else "degraded"
        else:
            overall_status = "degraded"
            model_health = {"status": "not_loaded", "message": "Model not loaded"}
        
        return {
            "status": overall_status,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "version": "1.0.0",
            "components": {
                "api": {"status": "healthy"},
                "model": model_health
            }
        }
        
    except Exception as e:
        logger.error(f"Global health check failed: {str(e)}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error": str(e)
            }
        )


# Metrics endpoint
@app.get(f"{settings.API_V1_STR}/metrics", status_code=200)
async def get_metrics():
    """Get application metrics."""
    try:
        from database.db import SessionLocal
        db = SessionLocal()
        
        try:
            # Get prediction metrics
            total_predictions = db.query(PredictionResult).count()
            churn_predictions = db.query(PredictionResult).filter(
                PredictionResult.prediction == 1
            ).count()
            
            avg_processing_time = db.query(PredictionResult).with_entities(
                func.avg(PredictionResult.processing_time_ms)
            ).scalar() or 0.0
            
            # Get recent activity (last hour)
            from datetime import datetime, timedelta
            last_hour = datetime.utcnow() - timedelta(hours=1)
            recent_predictions = db.query(PredictionResult).filter(
                PredictionResult.created_at >= last_hour
            ).count()
            
            metrics = {
                "predictions": {
                    "total": total_predictions,
                    "churn": churn_predictions,
                    "churn_rate": churn_predictions / max(total_predictions, 1),
                    "recent_1h": recent_predictions,
                    "avg_processing_time_ms": float(avg_processing_time)
                },
                "system": {
                    "uptime": "N/A",  # Would use uptime library in production
                    "memory_usage": "N/A",  # Would use psutil in production
                    "cpu_usage": "N/A"  # Would use psutil in production
                },
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
            }
            
            return metrics
            
        finally:
            db.close()
            
    except Exception as e:
        logger.error(f"Metrics retrieval failed: {str(e)}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "Metrics unavailable",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
            }
        )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )
