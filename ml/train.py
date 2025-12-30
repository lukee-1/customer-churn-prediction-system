"""
Model training pipeline for customer churn prediction.
"""
import os
import json
import uuid
import time
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, confusion_matrix,
    classification_report
)
import xgboost as xgb
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import joblib

from ml.data_processing import DataProcessor
from app.core.config import settings
from app.core.logging import get_logger, MLLogger

logger = get_logger(__name__)
ml_logger = MLLogger()


class ModelTrainer:
    """
    Handles model training for churn prediction.
    
    This class provides methods for:
    - Training multiple models
    - Cross-validation
    - Hyperparameter tuning
    - Model selection
    - MLflow experiment tracking
    """
    
    def __init__(self):
        """Initialize the model trainer."""
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_model_metrics = None
        self.data_processor = DataProcessor()
        
        # Configure MLflow
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        
        # Define model configurations
        self.model_configs = {
            'logistic_regression': {
                'model': LogisticRegression(
                    random_state=42,
                    max_iter=1000,
                    class_weight='balanced'
                ),
                'param_grid': {
                    'C': [0.1, 1.0, 10.0],
                    'penalty': ['l2'],
                    'solver': ['liblinear']
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(
                    random_state=42,
                    class_weight='balanced'
                ),
                'param_grid': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2]
                }
            },
            'xgboost': {
                'model': xgb.XGBClassifier(
                    random_state=42,
                    eval_metric='logloss',
                    use_label_encoder=False
                ),
                'param_grid': {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 6],
                    'learning_rate': [0.01, 0.1],
                    'subsample': [0.8, 1.0]
                }
            }
        }
    
    def train_model(
        self, 
        model_name: str, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None
    ) -> Dict[str, Any]:
        """
        Train a single model with cross-validation.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dict[str, Any]: Training results and metrics
        """
        if model_name not in self.model_configs:
            raise ValueError(f"Model '{model_name}' not supported")
        
        logger.info(f"Starting training for {model_name}")
        
        config = self.model_configs[model_name]
        model = config['model']
        
        # Start MLflow run
        with mlflow.start_run(run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            # Log training parameters
            mlflow.log_params({
                'model_type': model_name,
                'training_samples': len(X_train),
                'feature_count': X_train.shape[1]
            })
            
            # Cross-validation
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
            
            # Train final model
            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_proba_train = model.predict_proba(X_train)[:, 1]
            
            # Calculate metrics
            metrics = self._calculate_metrics(y_train, y_pred_train, y_pred_proba_train)
            metrics['cv_mean'] = cv_scores.mean()
            metrics['cv_std'] = cv_scores.std()
            metrics['training_time'] = training_time
            
            # Validation metrics if provided
            if X_val is not None and y_val is not None:
                y_pred_val = model.predict(X_val)
                y_pred_proba_val = model.predict_proba(X_val)[:, 1]
                val_metrics = self._calculate_metrics(y_val, y_pred_val, y_pred_proba_val)
                metrics.update({f'val_{k}': v for k, v in val_metrics.items()})
            
            # Log metrics to MLflow
            mlflow.log_metrics(metrics)
            
            # Log model
            if model_name == 'xgboost':
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")
            
            # Log feature importance if available
            if hasattr(model, 'feature_importances_'):
                feature_importance = dict(zip(
                    self.data_processor.get_feature_names(),
                    model.feature_importances_
                ))
                mlflow.log_dict(feature_importance, "feature_importance.json")
            
            # Store model
            self.models[model_name] = {
                'model': model,
                'metrics': metrics,
                'trained_at': datetime.now()
            }
            
            logger.info(f"Completed training for {model_name}, ROC-AUC: {metrics['roc_auc']:.4f}")
            
            return metrics
    
    def train_all_models(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train all configured models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dict[str, Dict[str, Any]]: Training results for all models
        """
        all_results = {}
        
        for model_name in self.model_configs.keys():
            try:
                results = self.train_model(model_name, X_train, y_train, X_val, y_val)
                all_results[model_name] = results
            except Exception as e:
                logger.error(f"Failed to train {model_name}: {str(e)}")
                all_results[model_name] = {'error': str(e)}
        
        # Select best model based on ROC-AUC
        self._select_best_model(all_results)
        
        return all_results
    
    def _select_best_model(self, all_results: Dict[str, Dict[str, Any]]) -> None:
        """
        Select the best model based on ROC-AUC score.
        
        Args:
            all_results: Training results for all models
        """
        best_score = -1
        best_model_name = None
        
        for model_name, results in all_results.items():
            if 'error' in results:
                continue
            
            # Use validation ROC-AUC if available, otherwise training ROC-AUC
            score_key = 'val_roc_auc' if 'val_roc_auc' in results else 'roc_auc'
            score = results.get(score_key, -1)
            
            if score > best_score:
                best_score = score
                best_model_name = model_name
        
        if best_model_name:
            self.best_model_name = best_model_name
            self.best_model = self.models[best_model_name]['model']
            self.best_model_metrics = all_results[best_model_name]
            
            logger.info(f"Best model selected: {best_model_name} with ROC-AUC: {best_score:.4f}")
        else:
            logger.warning("No valid model found for selection")
    
    def _calculate_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_pred_proba: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            Dict[str, float]: Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1': f1_score(y_true, y_pred, average='binary'),
            'roc_auc': roc_auc_score(y_true, y_pred_proba)
        }
        
        # Calculate precision-recall curve metrics
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        metrics['pr_auc'] = np.trapz(precision, recall)
        
        # Find optimal threshold (maximizing F1)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        metrics['optimal_threshold'] = thresholds[optimal_idx]
        metrics['optimal_f1'] = f1_scores[optimal_idx]
        
        return metrics
    
    def save_best_model(self, model_dir: str) -> str:
        """
        Save the best model to disk.
        
        Args:
            model_dir: Directory to save the model
            
        Returns:
            str: Path to the saved model
        """
        if self.best_model is None:
            raise ValueError("No best model available to save")
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        # Generate model version
        model_version = f"{self.best_model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_path = os.path.join(model_dir, f"{model_version}.joblib")
        
        # Save model and metadata
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'model_version': model_version,
            'metrics': self.best_model_metrics,
            'feature_names': self.data_processor.get_feature_names(),
            'trained_at': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, model_path)
        
        # Save preprocessor
        preprocessor_path = os.path.join(model_dir, f"{model_version}_preprocessor.joblib")
        self.data_processor.save_preprocessor(preprocessor_path)
        
        logger.info(f"Best model saved to {model_path}")
        
        return model_path
    
    def load_model(self, model_path: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            model_path: Path to the saved model
        """
        model_data = joblib.load(model_path)
        
        self.best_model = model_data['model']
        self.best_model_name = model_data['model_name']
        self.best_model_metrics = model_data['metrics']
        
        # Load preprocessor
        preprocessor_path = model_path.replace('.joblib', '_preprocessor.joblib')
        self.data_processor.load_preprocessor(preprocessor_path)
        
        logger.info(f"Model loaded from {model_path}")
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, float]:
        """
        Get feature importance from the best model.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Dict[str, float]: Feature importance scores
        """
        if self.best_model is None:
            raise ValueError("No model available")
        
        if not hasattr(self.best_model, 'feature_importances_'):
            raise ValueError("Model does not support feature importance")
        
        feature_names = self.data_processor.get_feature_names()
        importance_scores = self.best_model.feature_importances_
        
        # Create feature importance dictionary
        feature_importance = dict(zip(feature_names, importance_scores))
        
        # Sort by importance and return top N
        sorted_importance = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        )
        
        return sorted_importance
    
    def predict_proba(
        self, 
        X: np.ndarray, 
        threshold: float = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make probability predictions with the best model.
        
        Args:
            X: Input features
            threshold: Classification threshold (optional)
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Probabilities and predictions
        """
        if self.best_model is None:
            raise ValueError("No model available for prediction")
        
        # Get probabilities
        probabilities = self.best_model.predict_proba(X)[:, 1]
        
        # Use optimal threshold if not provided
        if threshold is None:
            threshold = self.best_model_metrics.get('optimal_threshold', 0.5)
        
        # Make predictions
        predictions = (probabilities >= threshold).astype(int)
        
        return probabilities, predictions
    
    def generate_training_report(self) -> Dict[str, Any]:
        """
        Generate a comprehensive training report.
        
        Returns:
            Dict[str, Any]: Training report
        """
        if not self.models:
            raise ValueError("No models have been trained")
        
        report = {
            'training_summary': {
                'total_models': len(self.models),
                'best_model': self.best_model_name,
                'best_model_metrics': self.best_model_metrics,
                'training_date': datetime.now().isoformat()
            },
            'model_comparison': {},
            'feature_importance': self.get_feature_importance()
        }
        
        # Add model comparison
        for model_name, model_data in self.models.items():
            report['model_comparison'][model_name] = model_data['metrics']
        
        return report
