"""
Model evaluation and comparison utilities.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional
from sklearn.metrics import (
    roc_curve, precision_recall_curve, confusion_matrix,
    classification_report, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from app.core.logging import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation utilities.
    
    This class provides methods for:
    - Model comparison
    - Performance visualization
    - Threshold optimization
    - Error analysis
    """
    
    def __init__(self):
        """Initialize the model evaluator."""
        self.evaluation_results = {}
    
    def evaluate_model(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Dict[str, Any]:
        """
        Evaluate a single model comprehensively.
        
        Args:
            model_name: Name of the model
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            Dict[str, Any]: Evaluation results
        """
        logger.info(f"Evaluating model: {model_name}")
        
        # Basic metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1': f1_score(y_true, y_pred, average='binary'),
            'roc_auc': roc_auc_score(y_true, y_pred_proba)
        }
        
        # ROC curve data
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)
        
        # Precision-Recall curve data
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = np.trapz(precision, recall)
        metrics['pr_auc'] = pr_auc
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Find optimal threshold
        optimal_threshold = self._find_optimal_threshold(y_true, y_pred_proba)
        
        # Classification report
        class_report = classification_report(y_true, y_pred, output_dict=True)
        
        # Store results
        results = {
            'model_name': model_name,
            'metrics': metrics,
            'roc_curve': {'fpr': fpr, 'tpr': tpr, 'thresholds': roc_thresholds},
            'pr_curve': {'precision': precision, 'recall': recall, 'thresholds': pr_thresholds},
            'confusion_matrix': cm,
            'optimal_threshold': optimal_threshold,
            'classification_report': class_report
        }
        
        self.evaluation_results[model_name] = results
        
        return results
    
    def compare_models(
        self,
        model_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compare multiple models and generate comparison report.
        
        Args:
            model_results: Dictionary of model evaluation results
            
        Returns:
            Dict[str, Any]: Comparison report
        """
        logger.info("Comparing models")
        
        # Create comparison dataframe
        comparison_data = []
        for model_name, results in model_results.items():
            metrics = results['metrics']
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics['roc_auc'],
                'PR-AUC': metrics['pr_auc']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Find best model for each metric
        best_models = {}
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'PR-AUC']:
            best_model = comparison_df.loc[comparison_df[metric].idxmax(), 'Model']
            best_models[metric] = best_model
        
        # Calculate statistical significance (simplified)
        significance_tests = self._perform_significance_tests(model_results)
        
        comparison_report = {
            'comparison_table': comparison_df.to_dict('records'),
            'best_models': best_models,
            'significance_tests': significance_tests,
            'recommendations': self._generate_recommendations(comparison_df, best_models)
        }
        
        return comparison_report
    
    def _find_optimal_threshold(
        self, 
        y_true: np.ndarray, 
        y_pred_proba: np.ndarray
    ) -> Dict[str, float]:
        """
        Find optimal classification threshold.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            Dict[str, float]: Threshold information
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        
        # Calculate F1 scores for each threshold
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        # Find threshold that maximizes F1
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        optimal_f1 = f1_scores[optimal_idx]
        
        # Find threshold for 90% recall
        recall_90_idx = np.where(recall >= 0.9)[0]
        if len(recall_90_idx) > 0:
            threshold_90_recall = thresholds[recall_90_idx[0]]
        else:
            threshold_90_recall = 0.0
        
        return {
            'optimal_threshold': optimal_threshold,
            'optimal_f1': optimal_f1,
            'threshold_90_recall': threshold_90_recall
        }
    
    def _perform_significance_tests(
        self, 
        model_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Perform statistical significance tests between models.
        
        Args:
            model_results: Model evaluation results
            
        Returns:
            Dict[str, Any]: Significance test results
        """
        # Simplified significance testing
        # In practice, you'd use proper statistical tests like McNemar's test
        significance_results = {}
        
        model_names = list(model_results.keys())
        for i, model1 in enumerate(model_names):
            for model2 in model_names[i+1:]:
                metrics1 = model_results[model1]['metrics']
                metrics2 = model_results[model2]['metrics']
                
                # Calculate differences in key metrics
                roc_auc_diff = metrics1['roc_auc'] - metrics2['roc_auc']
                f1_diff = metrics1['f1'] - metrics2['f1']
                
                significance_results[f"{model1}_vs_{model2}"] = {
                    'roc_auc_difference': roc_auc_diff,
                    'f1_difference': f1_diff,
                    'significance': 'statistically_significant' if abs(roc_auc_diff) > 0.02 else 'not_significant'
                }
        
        return significance_results
    
    def _generate_recommendations(
        self, 
        comparison_df: pd.DataFrame, 
        best_models: Dict[str, str]
    ) -> List[str]:
        """
        Generate model selection recommendations.
        
        Args:
            comparison_df: Comparison dataframe
            best_models: Best models for each metric
            
        Returns:
            List[str]: Recommendations
        """
        recommendations = []
        
        # Overall best model (based on ROC-AUC)
        best_overall = best_models['ROC-AUC']
        recommendations.append(
            f"Best overall model based on ROC-AUC: {best_overall}"
        )
        
        # Business context recommendations
        if best_models['Recall'] != best_overall:
            recommendations.append(
                f"For maximizing customer retention (high recall): {best_models['Recall']}"
            )
        
        if best_models['Precision'] != best_overall:
            recommendations.append(
                f"For minimizing false positives (high precision): {best_models['Precision']}"
            )
        
        # Performance considerations
        best_model_metrics = comparison_df[comparison_df['Model'] == best_overall].iloc[0]
        if best_model_metrics['ROC-AUC'] > 0.85:
            recommendations.append("Model performance is excellent (ROC-AUC > 0.85)")
        elif best_model_metrics['ROC-AUC'] > 0.75:
            recommendations.append("Model performance is good (ROC-AUC > 0.75)")
        else:
            recommendations.append("Model performance needs improvement (ROC-AUC < 0.75)")
        
        return recommendations
    
    def plot_roc_curves(
        self, 
        model_results: Dict[str, Dict[str, Any]],
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Plot ROC curves for multiple models.
        
        Args:
            model_results: Model evaluation results
            save_path: Path to save the plot (optional)
            
        Returns:
            go.Figure: Plotly figure
        """
        fig = go.Figure()
        
        # Add diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            line=dict(dash='dash', color='gray'),
            name='Random Classifier'
        ))
        
        # Add ROC curves for each model
        for model_name, results in model_results.items():
            roc_data = results['roc_curve']
            auc_score = results['metrics']['roc_auc']
            
            fig.add_trace(go.Scatter(
                x=roc_data['fpr'],
                y=roc_data['tpr'],
                mode='lines',
                name=f'{model_name} (AUC = {auc_score:.3f})',
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            width=800,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def plot_precision_recall_curves(
        self, 
        model_results: Dict[str, Dict[str, Any]],
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Plot Precision-Recall curves for multiple models.
        
        Args:
            model_results: Model evaluation results
            save_path: Path to save the plot (optional)
            
        Returns:
            go.Figure: Plotly figure
        """
        fig = go.Figure()
        
        # Add PR curves for each model
        for model_name, results in model_results.items():
            pr_data = results['pr_curve']
            auc_score = results['metrics']['pr_auc']
            
            fig.add_trace(go.Scatter(
                x=pr_data['recall'],
                y=pr_data['precision'],
                mode='lines',
                name=f'{model_name} (AUC = {auc_score:.3f})',
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title='Precision-Recall Curves Comparison',
            xaxis_title='Recall',
            yaxis_title='Precision',
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            width=800,
            height=600
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def plot_confusion_matrices(
        self, 
        model_results: Dict[str, Dict[str, Any]],
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Plot confusion matrices for multiple models.
        
        Args:
            model_results: Model evaluation results
            save_path: Path to save the plot (optional)
            
        Returns:
            go.Figure: Plotly figure
        """
        n_models = len(model_results)
        cols = 2
        rows = (n_models + 1) // 2
        
        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=list(model_results.keys()),
            specs=[[{"type": "heatmap"}] * cols] * rows
        )
        
        for i, (model_name, results) in enumerate(model_results.items()):
            row = (i // cols) + 1
            col = (i % cols) + 1
            
            cm = results['confusion_matrix']
            
            fig.add_trace(
                go.Heatmap(
                    z=cm,
                    colorscale='Blues',
                    showscale=False,
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 12}
                ),
                row=row,
                col=col
            )
        
        fig.update_layout(
            title='Confusion Matrices',
            width=800,
            height=400 * rows
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def plot_feature_importance(
        self, 
        feature_importance: Dict[str, float],
        top_n: int = 20,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """
        Plot feature importance.
        
        Args:
            feature_importance: Feature importance dictionary
            top_n: Number of top features to show
            save_path: Path to save the plot (optional)
            
        Returns:
            go.Figure: Plotly figure
        """
        # Sort features by importance
        sorted_features = sorted(
            feature_importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:top_n]
        
        features, importance = zip(*sorted_features)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(importance),
                y=list(features),
                orientation='h'
            )
        ])
        
        fig.update_layout(
            title=f'Top {top_n} Feature Importance',
            xaxis_title='Importance Score',
            yaxis_title='Features',
            height=600,
            margin=dict(l=200)
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def generate_evaluation_report(
        self, 
        model_results: Dict[str, Dict[str, Any]],
        output_dir: str
    ) -> Dict[str, str]:
        """
        Generate comprehensive evaluation report with visualizations.
        
        Args:
            model_results: Model evaluation results
            output_dir: Directory to save report files
            
        Returns:
            Dict[str, str]: Paths to generated files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate comparison report
        comparison_report = self.compare_models(model_results)
        
        # Generate plots
        roc_fig = self.plot_roc_curves(model_results)
        pr_fig = self.plot_precision_recall_curves(model_results)
        cm_fig = self.plot_confusion_matrices(model_results)
        
        # Save plots
        roc_path = os.path.join(output_dir, 'roc_curves.html')
        pr_path = os.path.join(output_dir, 'pr_curves.html')
        cm_path = os.path.join(output_dir, 'confusion_matrices.html')
        
        roc_fig.write_html(roc_path)
        pr_fig.write_html(pr_path)
        cm_fig.write_html(cm_path)
        
        # Save comparison report as JSON
        report_path = os.path.join(output_dir, 'evaluation_report.json')
        with open(report_path, 'w') as f:
            json.dump(comparison_report, f, indent=2, default=str)
        
        logger.info(f"Evaluation report generated in {output_dir}")
        
        return {
            'roc_curves': roc_path,
            'pr_curves': pr_path,
            'confusion_matrices': cm_path,
            'evaluation_report': report_path
        }
