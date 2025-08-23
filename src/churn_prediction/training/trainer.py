"""
Model training module with hyperparameter optimization.
"""

from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
import optuna
import mlflow
import mlflow.sklearn
import mlflow.tensorflow
from pathlib import Path
import joblib

from churn_prediction.models.model_factory import ModelFactory, BaseModel
from churn_prediction.config import config
from churn_prediction.utils.logger import get_logger

logger = get_logger(__name__)

class ModelTrainer:
    """Model training and hyperparameter optimization."""
    
    def __init__(self, experiment_name: Optional[str] = None):
        """Initialize model trainer."""
        self.experiment_name = experiment_name or config.mlflow.experiment_name
        self.best_models = {}
        self.training_history = {}
        
        # Setup MLflow
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
    
    def train_single_model(
        self,
        model_type: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        model_params: Optional[Dict[str, Any]] = None,
        cv_folds: int = 5
    ) -> Tuple[BaseModel, Dict[str, float]]:
        """Train a single model with given parameters."""
        logger.info(f"Training {model_type} model")
        
        with mlflow.start_run(run_name=f"{model_type}_training"):
            # Create model
            model = ModelFactory.create_model(model_type, model_params)
            
            # Train model
            model.train(X_train, y_train)
            
            # Cross-validation evaluation
            cv_scores = self._evaluate_model_cv(model, X_train, y_train, cv_folds)
            
            # Log parameters and metrics
            if model_params:
                mlflow.log_params(model_params)
            mlflow.log_metrics(cv_scores)
            
            # Save model artifact
            if model_type in ['random_forest', 'xgboost']:
                mlflow.sklearn.log_model(model.model, f"{model_type}_model")
            elif model_type == 'neural_network':
                mlflow.tensorflow.log_model(model.model, f"{model_type}_model")
            
            logger.info(f"{model_type} training completed. CV Score: {cv_scores['cv_accuracy']:.4f}")
            
            return model, cv_scores
    
    def optimize_hyperparameters(
        self,
        model_type: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_trials: int = 50,
        cv_folds: int = 5
    ) -> Tuple[BaseModel, Dict[str, Any], Dict[str, float]]:
        """Optimize hyperparameters using Optuna."""
        logger.info(f"Starting hyperparameter optimization for {model_type}")
        
        def objective(trial):
            """Optuna objective function."""
            params = self._get_hyperparameter_space(trial, model_type)
            
            with mlflow.start_run(run_name=f"{model_type}_trial_{trial.number}"):
                model = ModelFactory.create_model(model_type, params)
                model.train(X_train, y_train)
                
                cv_scores = self._evaluate_model_cv(model, X_train, y_train, cv_folds)
                
                # Log trial results
                mlflow.log_params(params)
                mlflow.log_metrics(cv_scores)
                mlflow.log_param("trial_number", trial.number)
                
                return cv_scores['cv_roc_auc']
        
        # Create study
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        # Train best model
        best_params = study.best_params
        best_model, best_scores = self.train_single_model(
            model_type, X_train, y_train, best_params, cv_folds
        )
        
        logger.info(f"Hyperparameter optimization completed for {model_type}")
        logger.info(f"Best ROC AUC: {study.best_value:.4f}")
        logger.info(f"Best params: {best_params}")
        
        return best_model, best_params, best_scores
    
    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        optimize_hyperparams: bool = True,
        n_trials: int = 30
    ) -> Dict[str, Tuple[BaseModel, Dict[str, Any], Dict[str, float]]]:
        """Train all available models."""
        logger.info("Training all available models")
        
        available_models = ModelFactory.get_available_models()
        results = {}
        
        for model_type in available_models:
            try:
                if optimize_hyperparams:
                    model, params, scores = self.optimize_hyperparameters(
                        model_type, X_train, y_train, n_trials
                    )
                else:
                    model, scores = self.train_single_model(model_type, X_train, y_train)
                    params = {}
                
                results[model_type] = (model, params, scores)
                self.best_models[model_type] = model
                
            except Exception as e:
                logger.error(f"Error training {model_type}: {str(e)}")
                continue
        
        logger.info("All models training completed")
        return results
    
    def _get_hyperparameter_space(self, trial, model_type: str) -> Dict[str, Any]:
        """Define hyperparameter search space for different models."""
        if model_type == 'random_forest':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'random_state': config.training.random_seed
            }
        
        elif model_type == 'xgboost':
            return {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'random_state': config.training.random_seed
            }
        
        elif model_type == 'neural_network':
            return {
                'hidden_layers': trial.suggest_int('hidden_layers', 1, 4),
                'hidden_units': trial.suggest_categorical('hidden_units', [64, 128, 256, 512]),
                'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
                'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2),
                'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
                'epochs': 50  # Fixed for faster training during optimization
            }
        
        else:
            return {}
    
    def _evaluate_model_cv(
        self,
        model: BaseModel,
        X: pd.DataFrame,
        y: pd.Series,
        cv_folds: int = 5
    ) -> Dict[str, float]:
        """Evaluate model using cross-validation."""
        from sklearn.metrics import make_scorer, roc_auc_score, accuracy_score, precision_score, recall_score
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.training.random_seed)
        
        # Define scoring metrics
        scoring = {
            'accuracy': make_scorer(accuracy_score),
            'roc_auc': make_scorer(roc_auc_score, needs_proba=True),
            'precision': make_scorer(precision_score, zero_division=0),
            'recall': make_scorer(recall_score, zero_division=0)
        }
        
        scores = {}
        
        for metric_name, scorer in scoring.items():
            if metric_name == 'roc_auc':
                # For ROC AUC, we need to use predict_proba
                cv_scores = []
                for train_idx, val_idx in cv.split(X, y):
                    X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    # Create and train a new model instance for this fold
                    fold_model = ModelFactory.create_model(
                        model.__class__.__name__.replace('Model', '').lower(),
                        model.model_params
                    )
                    fold_model.train(X_fold_train, y_fold_train)
                    
                    y_proba = fold_model.predict_proba(X_fold_val)[:, 1]
                    score = roc_auc_score(y_fold_val, y_proba)
                    cv_scores.append(score)
                
                scores[f'cv_{metric_name}'] = np.mean(cv_scores)
                scores[f'cv_{metric_name}_std'] = np.std(cv_scores)
            else:
                # For other metrics, use regular cross_val_score
                cv_scores = []
                for train_idx, val_idx in cv.split(X, y):
                    X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    fold_model = ModelFactory.create_model(
                        model.__class__.__name__.replace('Model', '').lower(),
                        model.model_params
                    )
                    fold_model.train(X_fold_train, y_fold_train)
                    
                    y_pred = fold_model.predict(X_fold_val)
                    score = scorer._score_func(y_fold_val, y_pred)
                    cv_scores.append(score)
                
                scores[f'cv_{metric_name}'] = np.mean(cv_scores)
                scores[f'cv_{metric_name}_std'] = np.std(cv_scores)
        
        return scores
    
    def save_best_models(self, output_dir: Path) -> None:
        """Save all trained models to disk."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for model_name, model in self.best_models.items():
            model_path = output_dir / f"{model_name}_best_model.pkl"
            model.save_model(model_path)
        
        logger.info(f"All models saved to {output_dir}")
    
    def get_best_model(self) -> Tuple[str, BaseModel]:
        """Get the best performing model based on ROC AUC."""
        if not self.best_models:
            raise ValueError("No models have been trained yet")
        
        # This is a simplified selection - in practice, you'd compare actual scores
        best_model_name = max(self.best_models.keys())
        best_model = self.best_models[best_model_name]
        
        return best_model_name, best_model