"""
Structured logging configuration.
"""
import logging
import sys
from typing import Any, Dict
import structlog
from structlog.stdlib import LoggerFactory


def configure_logging(log_level: str = "INFO") -> None:
    """
    Configure structured logging for the application.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer()
        ],
        context_class=dict,
        logger_factory=LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    
    # Configure standard logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level.upper())
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Get a structured logger instance.
    
    Args:
        name: Logger name (usually module name)
        
    Returns:
        BoundLogger: Structured logger instance
    """
    return structlog.get_logger(name)


class SecurityLogger:
    """Specialized logger for security events."""
    
    def __init__(self):
        self.logger = get_logger("security")
    
    def log_authentication_attempt(
        self, 
        email: str, 
        success: bool, 
        ip_address: str = None
    ) -> None:
        """Log authentication attempt."""
        self.logger.info(
            "authentication_attempt",
            email=email,
            success=success,
            ip_address=ip_address,
            event_type="authentication"
        )
    
    def log_suspicious_request(
        self, 
        endpoint: str, 
        reason: str, 
        ip_address: str = None
    ) -> None:
        """Log suspicious API request."""
        self.logger.warning(
            "suspicious_request",
            endpoint=endpoint,
            reason=reason,
            ip_address=ip_address,
            event_type="security"
        )
    
    def log_prediction_request(
        self, 
        request_id: str, 
        user_id: int = None,
        input_hash: str = None
    ) -> None:
        """Log prediction request."""
        self.logger.info(
            "prediction_request",
            request_id=request_id,
            user_id=user_id,
            input_hash=input_hash,
            event_type="prediction"
        )


class MLLogger:
    """Specialized logger for ML operations."""
    
    def __init__(self):
        self.logger = get_logger("ml")
    
    def log_training_start(
        self, 
        model_type: str, 
        data_hash: str, 
        parameters: Dict[str, Any]
    ) -> None:
        """Log model training start."""
        self.logger.info(
            "training_start",
            model_type=model_type,
            data_hash=data_hash,
            parameters=parameters,
            event_type="ml_training"
        )
    
    def log_training_complete(
        self, 
        model_type: str, 
        metrics: Dict[str, float],
        model_version: str
    ) -> None:
        """Log model training completion."""
        self.logger.info(
            "training_complete",
            model_type=model_type,
            metrics=metrics,
            model_version=model_version,
            event_type="ml_training"
        )
    
    def log_inference(
        self, 
        request_id: str, 
        model_version: str,
        prediction: int,
        probability: float,
        processing_time_ms: float
    ) -> None:
        """Log model inference."""
        self.logger.info(
            "inference",
            request_id=request_id,
            model_version=model_version,
            prediction=prediction,
            probability=probability,
            processing_time_ms=processing_time_ms,
            event_type="ml_inference"
        )
