"""
Model evaluation and comparison framework.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, accuracy_score,
    precision_score, recall_score, f1_score
)
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
import joblib

from churn_prediction.models.model_factory import BaseModel
from churn_prediction.utils.logger import get_logger

logger = get_logger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation and comparison."""
    
    def __init__(self):
        """Initialize model evaluator."""
        self.evaluation_results = {}
        self.comparison_metrics = {}
    
    def evaluate_single_model(
        self,
        model: BaseModel,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str
    ) -> Dict[str, Any]:
        """Evaluate a single model comprehensively."""
        logger.info(f"Evaluating {model_name} model")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Generate plots
        plots = self._generate_evaluation_plots(y_test, y_pred, y_pred_proba, model_name)
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        # Feature importance (if available)
        feature_importance = None
        if hasattr(model, 'get_feature_importance'):
            try:
                feature_importance = model.get_feature_importance()
            except:
                pass
        
        evaluation_result = {
            'model_name': model_name,
            'metrics': metrics,
            'classification_report': class_report,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'feature_importance': feature_importance,
            'plots': plots,
            'test_data': {'y_true': np.asarray(y_test)},
            'predictions': {
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
        }
        
        self.evaluation_results[model_name] = evaluation_result
        logger.info(f"{model_name} evaluation completed")
        
        return evaluation_result
    
    def evaluate_multiple_models(
        self,
        models: Dict[str, BaseModel],
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate multiple models and compare them."""
        logger.info("Evaluating multiple models")
        
        results = {}
        for model_name, model in models.items():
            results[model_name] = self.evaluate_single_model(model, X_test, y_test, model_name)
        
        # Generate comparison plots
        self._generate_comparison_plots()
        
        # Create comparison summary
        self.comparison_metrics = self._create_comparison_summary()
        
        logger.info("Multiple model evaluation completed")
        return results
    
    def _calculate_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
        }
        
        # Calculate specificity
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Calculate balanced accuracy
        metrics['balanced_accuracy'] = (metrics['recall'] + metrics['specificity']) / 2
        
        return metrics
    
    def _generate_evaluation_plots(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str
    ) -> Dict[str, Any]:
        """Generate evaluation plots for a single model."""
        plots = {}
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        roc_fig = go.Figure()
        roc_fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'{model_name} (AUC = {auc_score:.3f})',
            line=dict(width=2)
        ))
        roc_fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray')
        ))
        roc_fig.update_layout(
            title=f'ROC Curve - {model_name}',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=600, height=500
        )
        plots['roc_curve'] = roc_fig
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        pr_fig = go.Figure()
        pr_fig.add_trace(go.Scatter(
            x=recall, y=precision,
            mode='lines',
            name=f'{model_name}',
            line=dict(width=2)
        ))
        pr_fig.update_layout(
            title=f'Precision-Recall Curve - {model_name}',
            xaxis_title='Recall',
            yaxis_title='Precision',
            width=600, height=500
        )
        plots['precision_recall_curve'] = pr_fig
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        
        cm_fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Predicted No Churn', 'Predicted Churn'],
            y=['Actual No Churn', 'Actual Churn'],
            colorscale='Blues',
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 16}
        ))
        cm_fig.update_layout(
            title=f'Confusion Matrix - {model_name}',
            width=500, height=400
        )
        plots['confusion_matrix'] = cm_fig
        
        # Prediction Distribution
        pred_dist_fig = go.Figure()
        
        # Histogram for class 0 (no churn)
        no_churn_probs = y_pred_proba[y_true == 0]
        pred_dist_fig.add_trace(go.Histogram(
            x=no_churn_probs,
            name='No Churn',
            opacity=0.7,
            nbinsx=50
        ))
        
        # Histogram for class 1 (churn)
        churn_probs = y_pred_proba[y_true == 1]
        pred_dist_fig.add_trace(go.Histogram(
            x=churn_probs,
            name='Churn',
            opacity=0.7,
            nbinsx=50
        ))
        
        pred_dist_fig.update_layout(
            title=f'Prediction Probability Distribution - {model_name}',
            xaxis_title='Predicted Probability',
            yaxis_title='Count',
            barmode='overlay',
            width=600, height=400
        )
        plots['prediction_distribution'] = pred_dist_fig
        
        return plots
    
    def _generate_comparison_plots(self) -> None:
        """Generate comparison plots for all evaluated models."""
        if len(self.evaluation_results) < 2:
            return
        
        # ROC Curves Comparison
        roc_comparison_fig = go.Figure()
        
        for model_name, results in self.evaluation_results.items():
            y_true = None  # Would need to store this
            y_pred_proba = results['predictions']['y_pred_proba']
            
            # Note: This is simplified - in practice, you'd store y_true
            if 'test_data' in results:
                fpr, tpr, _ = roc_curve(results['test_data']['y_true'], y_pred_proba)
                auc_score = results['metrics']['roc_auc']
                
                roc_comparison_fig.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    mode='lines',
                    name=f'{model_name} (AUC = {auc_score:.3f})',
                    line=dict(width=2)
                ))
        
        roc_comparison_fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray')
        ))
        
        roc_comparison_fig.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=800, height=600
        )
        
        self.comparison_plots = {'roc_comparison': roc_comparison_fig}
    
    def _create_comparison_summary(self) -> pd.DataFrame:
        """Create a summary comparison of all models."""
        comparison_data = []
        
        for model_name, results in self.evaluation_results.items():
            metrics = results['metrics']
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'ROC AUC': metrics['roc_auc'],
                'Specificity': metrics['specificity'],
                'Balanced Accuracy': metrics['balanced_accuracy']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.round(4)
        
        return comparison_df
    
    def get_best_model(self, metric: str = 'roc_auc') -> Tuple[str, Dict[str, Any]]:
        """Get the best performing model based on specified metric."""
        if not self.evaluation_results:
            raise ValueError("No models have been evaluated yet")
        
        best_score = -1
        best_model_name = None
        
        for model_name, results in self.evaluation_results.items():
            score = results['metrics'].get(metric, 0)
            if score > best_score:
                best_score = score
                best_model_name = model_name
        
        return best_model_name, self.evaluation_results[best_model_name]
    
    def save_evaluation_report(self, output_dir: Path) -> None:
        """Save comprehensive evaluation report."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save comparison metrics
        if hasattr(self, 'comparison_metrics') and isinstance(self.comparison_metrics, pd.DataFrame):
            self.comparison_metrics.to_csv(output_dir / 'model_comparison.csv', index=False)
        
        # Save individual model results
        for model_name, results in self.evaluation_results.items():
            model_dir = output_dir / model_name
            model_dir.mkdir(exist_ok=True)
            
            # Save metrics
            metrics_df = pd.DataFrame([results['metrics']])
            metrics_df.to_csv(model_dir / 'metrics.csv', index=False)
            
            # Save classification report
            class_report_df = pd.DataFrame(results['classification_report']).transpose()
            class_report_df.to_csv(model_dir / 'classification_report.csv')
            
            # Save feature importance if available
            if results['feature_importance'] is not None:
                results['feature_importance'].to_csv(model_dir / 'feature_importance.csv')
        
        # Save complete evaluation results
        joblib.dump(self.evaluation_results, output_dir / 'evaluation_results.pkl')
        
        logger.info(f"Evaluation report saved to {output_dir}")
    
    def load_evaluation_results(self, filepath: Path) -> None:
        """Load evaluation results from disk."""
        self.evaluation_results = joblib.load(filepath)
        logger.info(f"Evaluation results loaded from {filepath}")
    
    def print_summary(self) -> None:
        """Print evaluation summary to console."""
        if hasattr(self, 'comparison_metrics') and isinstance(self.comparison_metrics, pd.DataFrame):
            print("\n" + "="*80)
            print("MODEL COMPARISON SUMMARY")
            print("="*80)
            print(self.comparison_metrics.to_string(index=False))
            
            # Best model by different metrics
            print("\n" + "-"*50)
            print("BEST MODELS BY METRIC:")
            print("-"*50)
            
            for metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
                best_model, _ = self.get_best_model(metric)
                best_score = self.evaluation_results[best_model]['metrics'][metric]
                print(f"{metric.upper()}: {best_model} ({best_score:.4f})")
        else:
            print("No comparison metrics available. Run evaluate_multiple_models first.")