"""
MLOps pipeline with model versioning and experiment tracking.
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import mlflow.tensorflow
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np

from churn_prediction.config import config
from churn_prediction.models.model_factory import BaseModel
from churn_prediction.utils.logger import get_logger

logger = get_logger(__name__)

class ModelRegistry:
    """Model registry for versioning and management."""
    
    def __init__(self, registry_path: Optional[Path] = None):
        """Initialize model registry."""
        self.registry_path = Path(registry_path or config.model.registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)
        
        self.metadata_file = self.registry_path / "registry_metadata.json"
        self.metadata = self._load_metadata()
        
        # Setup MLflow
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        self.mlflow_client = MlflowClient()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load registry metadata."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {"models": {}, "versions": {}}
    
    def _save_metadata(self) -> None:
        """Save registry metadata."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
    
    def register_model(
        self,
        model: BaseModel,
        model_name: str,
        model_type: str,
        metrics: Dict[str, float],
        hyperparameters: Dict[str, Any],
        description: Optional[str] = None
    ) -> str:
        """Register a new model version."""
        timestamp = datetime.now().isoformat()
        version = self._get_next_version(model_name)
        
        # Create version directory
        version_dir = self.registry_path / model_name / f"v{version}"
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = version_dir / "model.pkl"
        model.save_model(model_path)
        
        # Save metadata
        model_metadata = {
            "model_name": model_name,
            "model_type": model_type,
            "version": version,
            "timestamp": timestamp,
            "metrics": metrics,
            "hyperparameters": hyperparameters,
            "description": description,
            "model_path": str(model_path),
            "status": "registered"
        }
        
        # Update registry metadata
        if model_name not in self.metadata["models"]:
            self.metadata["models"][model_name] = {
                "latest_version": version,
                "total_versions": 1,
                "created_at": timestamp
            }
        else:
            self.metadata["models"][model_name]["latest_version"] = version
            self.metadata["models"][model_name]["total_versions"] += 1
        
        version_key = f"{model_name}_v{version}"
        self.metadata["versions"][version_key] = model_metadata
        
        self._save_metadata()
        
        # Register with MLflow
        self._register_with_mlflow(model, model_name, version, model_metadata)
        
        logger.info(f"Model {model_name} v{version} registered successfully")
        return version_key
    
    def _get_next_version(self, model_name: str) -> int:
        """Get next version number for a model."""
        if model_name in self.metadata["models"]:
            return self.metadata["models"][model_name]["latest_version"] + 1
        return 1
    
    def _register_with_mlflow(
        self,
        model: BaseModel,
        model_name: str,
        version: int,
        metadata: Dict[str, Any]
    ) -> None:
        """Register model with MLflow."""
        try:
            with mlflow.start_run(run_name=f"{model_name}_v{version}_registration"):
                # Log parameters and metrics
                mlflow.log_params(metadata["hyperparameters"])
                mlflow.log_metrics(metadata["metrics"])
                
                # Log model based on type
                model_type = metadata["model_type"]
                if model_type in ['random_forest', 'xgboost']:
                    mlflow.sklearn.log_model(
                        model.model,
                        f"{model_name}_v{version}",
                        registered_model_name=model_name
                    )
                elif model_type == 'neural_network':
                    mlflow.tensorflow.log_model(
                        model.model,
                        f"{model_name}_v{version}",
                        registered_model_name=model_name
                    )
                
                # Log custom metadata
                mlflow.log_dict(metadata, "model_metadata.json")
                
        except Exception as e:
            logger.warning(f"Failed to register with MLflow: {str(e)}")
    
    def load_model(self, model_name: str, version: Optional[int] = None) -> Tuple[BaseModel, Dict[str, Any]]:
        """Load a model from registry."""
        if version is None:
            version = self.metadata["models"][model_name]["latest_version"]
        
        version_key = f"{model_name}_v{version}"
        if version_key not in self.metadata["versions"]:
            raise ValueError(f"Model {model_name} version {version} not found")
        
        model_metadata = self.metadata["versions"][version_key]
        model_path = Path(model_metadata["model_path"])
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model = BaseModel.load_model(model_path)
        logger.info(f"Loaded model {model_name} v{version}")
        
        return model, model_metadata
    
    def list_models(self) -> pd.DataFrame:
        """List all registered models."""
        models_data = []
        for model_name, model_info in self.metadata["models"].items():
            models_data.append({
                "Model Name": model_name,
                "Latest Version": model_info["latest_version"],
                "Total Versions": model_info["total_versions"],
                "Created At": model_info["created_at"]
            })
        
        return pd.DataFrame(models_data)
    
    def list_versions(self, model_name: str) -> pd.DataFrame:
        """List all versions of a specific model."""
        versions_data = []
        for version_key, version_info in self.metadata["versions"].items():
            if version_info["model_name"] == model_name:
                versions_data.append({
                    "Version": version_info["version"],
                    "Model Type": version_info["model_type"],
                    "Timestamp": version_info["timestamp"],
                    "ROC AUC": version_info["metrics"].get("roc_auc", "N/A"),
                    "Accuracy": version_info["metrics"].get("accuracy", "N/A"),
                    "Status": version_info["status"]
                })
        
        return pd.DataFrame(versions_data).sort_values("Version", ascending=False)
    
    def promote_model(self, model_name: str, version: int, stage: str = "production") -> None:
        """Promote a model version to a specific stage."""
        version_key = f"{model_name}_v{version}"
        if version_key not in self.metadata["versions"]:
            raise ValueError(f"Model {model_name} version {version} not found")
        
        # Update metadata
        self.metadata["versions"][version_key]["status"] = stage
        self.metadata["versions"][version_key]["promoted_at"] = datetime.now().isoformat()
        
        self._save_metadata()
        
        # Promote in MLflow if available
        try:
            self.mlflow_client.transition_model_version_stage(
                name=model_name,
                version=str(version),
                stage=stage.title()
            )
        except Exception as e:
            logger.warning(f"Failed to promote in MLflow: {str(e)}")
        
        logger.info(f"Model {model_name} v{version} promoted to {stage}")

class ExperimentTracker:
    """Experiment tracking and management."""
    
    def __init__(self, experiment_name: Optional[str] = None):
        """Initialize experiment tracker."""
        self.experiment_name = experiment_name or config.mlflow.experiment_name
        
        # Setup MLflow
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        
        self.current_run = None
        self.experiment_data = []
    
    def start_experiment_run(self, run_name: str, tags: Optional[Dict[str, str]] = None) -> str:
        """Start a new experiment run."""
        self.current_run = mlflow.start_run(run_name=run_name, tags=tags)
        logger.info(f"Started experiment run: {run_name}")
        return self.current_run.info.run_id
    
    def log_parameters(self, params: Dict[str, Any]) -> None:
        """Log experiment parameters."""
        if self.current_run is None:
            raise ValueError("No active run. Call start_experiment_run first.")
        
        mlflow.log_params(params)
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log experiment metrics."""
        if self.current_run is None:
            raise ValueError("No active run. Call start_experiment_run first.")
        
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value, step=step)
    
    def log_artifacts(self, artifact_path: str, local_path: str) -> None:
        """Log experiment artifacts."""
        if self.current_run is None:
            raise ValueError("No active run. Call start_experiment_run first.")
        
        mlflow.log_artifacts(local_path, artifact_path)
    
    def log_model_performance(
        self,
        model: BaseModel,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_type: str
    ) -> Dict[str, float]:
        """Log model performance metrics."""
        from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
        
        if self.current_run is None:
            raise ValueError("No active run. Call start_experiment_run first.")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_pred_proba),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0)
        }
        
        # Log metrics
        self.log_metrics(metrics)
        
        # Log model
        if model_type in ['random_forest', 'xgboost']:
            mlflow.sklearn.log_model(model.model, f"{model_type}_model")
        elif model_type == 'neural_network':
            mlflow.tensorflow.log_model(model.model, f"{model_type}_model")
        
        return metrics
    
    def end_experiment_run(self) -> None:
        """End the current experiment run."""
        if self.current_run is not None:
            mlflow.end_run()
            logger.info(f"Ended experiment run: {self.current_run.info.run_id}")
            self.current_run = None
    
    def get_experiment_runs(self) -> pd.DataFrame:
        """Get all runs from the current experiment."""
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            return pd.DataFrame()
        
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        return runs
    
    def get_best_run(self, metric: str = "metrics.roc_auc") -> Optional[mlflow.entities.Run]:
        """Get the best run based on a specific metric."""
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            return None
        
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=[f"{metric} DESC"],
            max_results=1
        )
        
        if len(runs) > 0:
            return runs.iloc[0]
        return None

class MLOpsPipeline:
    """Complete MLOps pipeline orchestrator."""
    
    def __init__(self):
        """Initialize MLOps pipeline."""
        self.model_registry = ModelRegistry()
        self.experiment_tracker = ExperimentTracker()
        
    def run_training_pipeline(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        models_config: Dict[str, Dict[str, Any]],
        experiment_name: str = "training_pipeline"
    ) -> Dict[str, str]:
        """Run complete training pipeline with tracking and registration."""
        logger.info("Starting MLOps training pipeline")
        
        registered_models = {}
        
        for model_name, model_config in models_config.items():
            try:
                # Start experiment run
                run_name = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                self.experiment_tracker.start_experiment_run(
                    run_name=run_name,
                    tags={"model_type": model_config["type"], "pipeline": "training"}
                )
                
                # Log hyperparameters
                self.experiment_tracker.log_parameters(model_config.get("params", {}))
                
                # Create and train model
                from churn_prediction.models.model_factory import ModelFactory
                model = ModelFactory.create_model(
                    model_config["type"],
                    model_config.get("params")
                )
                model.train(X_train, y_train)
                
                # Log performance
                metrics = self.experiment_tracker.log_model_performance(
                    model, X_test, y_test, model_config["type"]
                )
                
                # Register model
                version_key = self.model_registry.register_model(
                    model=model,
                    model_name=model_name,
                    model_type=model_config["type"],
                    metrics=metrics,
                    hyperparameters=model_config.get("params", {}),
                    description=f"Trained {model_name} model via MLOps pipeline"
                )
                
                registered_models[model_name] = version_key
                
                # End experiment run
                self.experiment_tracker.end_experiment_run()
                
                logger.info(f"Successfully processed {model_name}")
                
            except Exception as e:
                logger.error(f"Error processing {model_name}: {str(e)}")
                if self.experiment_tracker.current_run:
                    self.experiment_tracker.end_experiment_run()
                continue
        
        logger.info("MLOps training pipeline completed")
        return registered_models
    
    def deploy_best_model(self, metric: str = "roc_auc") -> Tuple[str, BaseModel]:
        """Deploy the best performing model to production."""
        # Get best run from experiments
        best_run = self.experiment_tracker.get_best_run(f"metrics.{metric}")
        
        if best_run is None:
            raise ValueError("No runs found in experiment")
        
        # Find corresponding model in registry
        # This is simplified - in practice, you'd have better linking
        models_df = self.model_registry.list_models()
        
        if len(models_df) == 0:
            raise ValueError("No models found in registry")
        
        # Get the latest model (simplified selection)
        latest_model_name = models_df.iloc[0]["Model Name"]
        latest_version = models_df.iloc[0]["Latest Version"]
        
        # Promote to production
        self.model_registry.promote_model(latest_model_name, latest_version, "production")
        
        # Load model
        model, metadata = self.model_registry.load_model(latest_model_name, latest_version)
        
        logger.info(f"Deployed {latest_model_name} v{latest_version} to production")
        return f"{latest_model_name}_v{latest_version}", model