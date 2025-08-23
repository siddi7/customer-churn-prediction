"""
Metrics collection and monitoring for the ML pipeline.
"""

import time
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
import json
from pathlib import Path
import prometheus_client
from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry

from churn_prediction.utils.logger import get_logger

logger = get_logger(__name__)

@dataclass
class PredictionMetrics:
    """Data class for prediction metrics."""
    timestamp: datetime
    model_name: str
    prediction_time: float
    input_features: int
    prediction_result: str
    confidence: float
    customer_id: str

@dataclass
class ModelPerformanceMetrics:
    """Data class for model performance metrics."""
    timestamp: datetime
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    data_drift_score: Optional[float] = None

class MetricsCollector:
    """Collect and export metrics for monitoring."""
    
    def __init__(self, registry: Optional[CollectorRegistry] = None):
        """Initialize metrics collector."""
        self.registry = registry or prometheus_client.REGISTRY
        
        # Prediction metrics
        self.prediction_total = Counter(
            'churn_predictions_total',
            'Total number of predictions made',
            ['model_name', 'prediction_result'],
            registry=self.registry
        )
        
        self.prediction_duration = Histogram(
            'churn_prediction_duration_seconds',
            'Time spent making predictions',
            ['model_name'],
            registry=self.registry
        )
        
        self.prediction_confidence = Histogram(
            'churn_prediction_confidence',
            'Confidence score of predictions',
            ['model_name', 'prediction_result'],
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            registry=self.registry
        )
        
        # Model performance metrics
        self.model_accuracy = Gauge(
            'churn_model_accuracy',
            'Current model accuracy',
            ['model_name'],
            registry=self.registry
        )
        
        self.model_precision = Gauge(
            'churn_model_precision',
            'Current model precision',
            ['model_name'],
            registry=self.registry
        )
        
        self.model_recall = Gauge(
            'churn_model_recall',
            'Current model recall',
            ['model_name'],
            registry=self.registry
        )
        
        self.data_drift_score = Gauge(
            'churn_data_drift_score',
            'Data drift detection score',
            ['model_name'],
            registry=self.registry
        )
        
        # API metrics
        self.api_requests_total = Counter(
            'churn_api_requests_total',
            'Total API requests',
            ['method', 'endpoint', 'status_code'],
            registry=self.registry
        )
        
        self.api_request_duration = Histogram(
            'churn_api_request_duration_seconds',
            'API request duration',
            ['method', 'endpoint'],
            registry=self.registry
        )
        
        # System metrics
        self.model_memory_usage = Gauge(
            'churn_model_memory_usage_bytes',
            'Memory usage of loaded models',
            ['model_name'],
            registry=self.registry
        )
        
        # Storage for metrics history
        self.prediction_history: List[PredictionMetrics] = []
        self.performance_history: List[ModelPerformanceMetrics] = []
        
    def record_prediction(
        self,
        model_name: str,
        prediction_time: float,
        input_features: int,
        prediction_result: str,
        confidence: float,
        customer_id: str
    ) -> None:
        """Record a prediction event."""
        # Update Prometheus metrics
        self.prediction_total.labels(
            model_name=model_name,
            prediction_result=prediction_result
        ).inc()
        
        self.prediction_duration.labels(model_name=model_name).observe(prediction_time)
        
        self.prediction_confidence.labels(
            model_name=model_name,
            prediction_result=prediction_result
        ).observe(confidence)
        
        # Store in history
        metrics = PredictionMetrics(
            timestamp=datetime.now(),
            model_name=model_name,
            prediction_time=prediction_time,
            input_features=input_features,
            prediction_result=prediction_result,
            confidence=confidence,
            customer_id=customer_id
        )
        self.prediction_history.append(metrics)
        
        # Keep only last 10000 predictions to avoid memory issues
        if len(self.prediction_history) > 10000:
            self.prediction_history = self.prediction_history[-10000:]
        
        logger.debug(f"Recorded prediction for customer {customer_id}")
    
    def record_model_performance(
        self,
        model_name: str,
        accuracy: float,
        precision: float,
        recall: float,
        f1_score: float,
        roc_auc: float,
        data_drift_score: Optional[float] = None
    ) -> None:
        """Record model performance metrics."""
        # Update Prometheus metrics
        self.model_accuracy.labels(model_name=model_name).set(accuracy)
        self.model_precision.labels(model_name=model_name).set(precision)
        self.model_recall.labels(model_name=model_name).set(recall)
        
        if data_drift_score is not None:
            self.data_drift_score.labels(model_name=model_name).set(data_drift_score)
        
        # Store in history
        metrics = ModelPerformanceMetrics(
            timestamp=datetime.now(),
            model_name=model_name,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            roc_auc=roc_auc,
            data_drift_score=data_drift_score
        )
        self.performance_history.append(metrics)
        
        # Keep only last 1000 performance records
        if len(self.performance_history) > 1000:
            self.performance_history = self.performance_history[-1000:]
        
        logger.info(f"Recorded performance metrics for {model_name}: accuracy={accuracy:.3f}")
    
    def record_api_request(
        self,
        method: str,
        endpoint: str,
        status_code: int,
        duration: float
    ) -> None:
        """Record API request metrics."""
        self.api_requests_total.labels(
            method=method,
            endpoint=endpoint,
            status_code=str(status_code)
        ).inc()
        
        self.api_request_duration.labels(
            method=method,
            endpoint=endpoint
        ).observe(duration)
    
    def record_model_memory_usage(self, model_name: str, memory_bytes: int) -> None:
        """Record model memory usage."""
        self.model_memory_usage.labels(model_name=model_name).set(memory_bytes)
    
    def get_prediction_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get prediction summary for the last N hours."""
        cutoff_time = datetime.now().timestamp() - (hours * 3600)
        
        recent_predictions = [
            p for p in self.prediction_history
            if p.timestamp.timestamp() > cutoff_time
        ]
        
        if not recent_predictions:
            return {"total_predictions": 0, "timeframe_hours": hours}
        
        total_predictions = len(recent_predictions)
        churn_predictions = sum(1 for p in recent_predictions if p.prediction_result == "Yes")
        avg_confidence = sum(p.confidence for p in recent_predictions) / total_predictions
        avg_prediction_time = sum(p.prediction_time for p in recent_predictions) / total_predictions
        
        return {
            "total_predictions": total_predictions,
            "churn_predictions": churn_predictions,
            "churn_rate": churn_predictions / total_predictions if total_predictions > 0 else 0,
            "avg_confidence": avg_confidence,
            "avg_prediction_time": avg_prediction_time,
            "timeframe_hours": hours
        }
    
    def get_model_health_status(self, model_name: str) -> Dict[str, Any]:
        """Get current health status of a model."""
        # Get latest performance metrics
        latest_performance = None
        for metrics in reversed(self.performance_history):
            if metrics.model_name == model_name:
                latest_performance = metrics
                break
        
        if not latest_performance:
            return {"status": "unknown", "reason": "No performance data available"}
        
        # Simple health checks
        health_status = "healthy"
        issues = []
        
        if latest_performance.accuracy < 0.7:
            health_status = "degraded"
            issues.append(f"Low accuracy: {latest_performance.accuracy:.3f}")
        
        if latest_performance.data_drift_score and latest_performance.data_drift_score > 0.5:
            health_status = "degraded"
            issues.append(f"High data drift: {latest_performance.data_drift_score:.3f}")
        
        # Check recent prediction volume
        recent_predictions = [
            p for p in self.prediction_history[-100:]
            if p.model_name == model_name
        ]
        
        if len(recent_predictions) == 0:
            health_status = "inactive"
            issues.append("No recent predictions")
        
        return {
            "status": health_status,
            "issues": issues,
            "latest_accuracy": latest_performance.accuracy,
            "latest_update": latest_performance.timestamp.isoformat(),
            "recent_predictions": len(recent_predictions)
        }
    
    def export_metrics_to_file(self, filepath: Path) -> None:
        """Export metrics to JSON file."""
        export_data = {
            "export_timestamp": datetime.now().isoformat(),
            "prediction_summary_24h": self.get_prediction_summary(24),
            "performance_history": [
                {
                    "timestamp": m.timestamp.isoformat(),
                    "model_name": m.model_name,
                    "accuracy": m.accuracy,
                    "precision": m.precision,
                    "recall": m.recall,
                    "f1_score": m.f1_score,
                    "roc_auc": m.roc_auc,
                    "data_drift_score": m.data_drift_score
                }
                for m in self.performance_history[-100:]  # Last 100 records
            ]
        }
        
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        logger.info(f"Metrics exported to {filepath}")

# Global metrics collector instance
metrics_collector = MetricsCollector()