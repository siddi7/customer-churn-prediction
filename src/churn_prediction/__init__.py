"""
Customer Churn Prediction ML Pipeline

An industry-level machine learning pipeline for predicting customer churn
with comprehensive MLOps practices, monitoring, and deployment capabilities.

Author: ML Engineering Team
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "ML Engineering Team"
__email__ = "ml-team@company.com"

from churn_prediction.models.model_factory import ModelFactory
from churn_prediction.data.data_loader import DataLoader
from churn_prediction.features.feature_engineer import FeatureEngineer
from churn_prediction.training.trainer import ModelTrainer
from churn_prediction.evaluation.evaluator import ModelEvaluator

__all__ = [
    "ModelFactory",
    "DataLoader", 
    "FeatureEngineer",
    "ModelTrainer",
    "ModelEvaluator",
]