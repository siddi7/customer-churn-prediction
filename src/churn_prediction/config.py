"""
Configuration management for the churn prediction pipeline.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseSettings, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class DatabaseConfig(BaseSettings):
    """Database configuration."""
    url: str = Field(default="postgresql://user:password@localhost:5432/churn_db", env="DATABASE_URL")
    redis_url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")

class MLflowConfig(BaseSettings):
    """MLflow configuration."""
    tracking_uri: str = Field(default="http://localhost:5000", env="MLFLOW_TRACKING_URI")
    experiment_name: str = Field(default="customer_churn_prediction", env="MLFLOW_EXPERIMENT_NAME")

class WandbConfig(BaseSettings):
    """Weights & Biases configuration."""
    project: str = Field(default="customer-churn-prediction", env="WANDB_PROJECT")
    api_key: Optional[str] = Field(default=None, env="WANDB_API_KEY")

class ModelConfig(BaseSettings):
    """Model configuration."""
    registry_path: str = Field(default="./models", env="MODEL_REGISTRY_PATH")
    default_model_name: str = Field(default="churn_classifier", env="DEFAULT_MODEL_NAME")
    default_model_version: str = Field(default="latest", env="DEFAULT_MODEL_VERSION")

class APIConfig(BaseSettings):
    """API configuration."""
    host: str = Field(default="0.0.0.0", env="API_HOST")
    port: int = Field(default=8000, env="API_PORT")
    workers: int = Field(default=4, env="API_WORKERS")
    title: str = Field(default="Customer Churn Prediction API", env="API_TITLE")
    version: str = Field(default="1.0.0", env="API_VERSION")

class MonitoringConfig(BaseSettings):
    """Monitoring configuration."""
    prometheus_port: int = Field(default=9090, env="PROMETHEUS_PORT")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_format: str = Field(default="json", env="LOG_FORMAT")

class DataConfig(BaseSettings):
    """Data configuration."""
    data_path: str = Field(default="./data", env="DATA_PATH")
    raw_data_path: str = Field(default="./data/raw", env="RAW_DATA_PATH")
    processed_data_path: str = Field(default="./data/processed", env="PROCESSED_DATA_PATH")
    features_data_path: str = Field(default="./data/features", env="FEATURES_DATA_PATH")

class TrainingConfig(BaseSettings):
    """Training configuration."""
    random_seed: int = Field(default=42, env="RANDOM_SEED")
    train_test_split: float = Field(default=0.2, env="TRAIN_TEST_SPLIT")
    validation_split: float = Field(default=0.2, env="VALIDATION_SPLIT")
    cross_validation_folds: int = Field(default=5, env="CROSS_VALIDATION_FOLDS")

class HyperparametersConfig(BaseSettings):
    """Model hyperparameters configuration."""
    # XGBoost
    xgb_n_estimators: int = Field(default=100, env="XGB_N_ESTIMATORS")
    xgb_max_depth: int = Field(default=6, env="XGB_MAX_DEPTH")
    xgb_learning_rate: float = Field(default=0.1, env="XGB_LEARNING_RATE")
    
    # Random Forest
    rf_n_estimators: int = Field(default=100, env="RF_N_ESTIMATORS")
    rf_max_depth: int = Field(default=10, env="RF_MAX_DEPTH")
    
    # Neural Network
    nn_hidden_layers: int = Field(default=2, env="NN_HIDDEN_LAYERS")
    nn_hidden_units: int = Field(default=128, env="NN_HIDDEN_UNITS")
    nn_dropout_rate: float = Field(default=0.3, env="NN_DROPOUT_RATE")
    nn_learning_rate: float = Field(default=0.001, env="NN_LEARNING_RATE")

class SecurityConfig(BaseSettings):
    """Security configuration."""
    secret_key: str = Field(default="your_secret_key_here", env="SECRET_KEY")
    jwt_secret_key: str = Field(default="your_jwt_secret_key_here", env="JWT_SECRET_KEY")
    jwt_algorithm: str = Field(default="HS256", env="JWT_ALGORITHM")
    jwt_expiration_minutes: int = Field(default=60, env="JWT_EXPIRATION_MINUTES")

class Config:
    """Main configuration class."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration."""
        self.database = DatabaseConfig()
        self.mlflow = MLflowConfig()
        self.wandb = WandbConfig()
        self.model = ModelConfig()
        self.api = APIConfig()
        self.monitoring = MonitoringConfig()
        self.data = DataConfig()
        self.training = TrainingConfig()
        self.hyperparameters = HyperparametersConfig()
        self.security = SecurityConfig()
        
        # Load additional configuration from YAML if provided
        if config_path:
            self.load_yaml_config(config_path)
    
    def load_yaml_config(self, config_path: str) -> None:
        """Load configuration from YAML file."""
        config_file = Path(config_path)
        if config_file.exists():
            with open(config_file, 'r') as f:
                yaml_config = yaml.safe_load(f)
                self._update_config_from_dict(yaml_config)
    
    def _update_config_from_dict(self, config_dict: Dict[str, Any]) -> None:
        """Update configuration from dictionary."""
        for section, values in config_dict.items():
            if hasattr(self, section):
                config_section = getattr(self, section)
                for key, value in values.items():
                    if hasattr(config_section, key):
                        setattr(config_section, key, value)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "database": self.database.dict(),
            "mlflow": self.mlflow.dict(),
            "wandb": self.wandb.dict(),
            "model": self.model.dict(),
            "api": self.api.dict(),
            "monitoring": self.monitoring.dict(),
            "data": self.data.dict(),
            "training": self.training.dict(),
            "hyperparameters": self.hyperparameters.dict(),
            "security": self.security.dict(),
        }

# Global configuration instance
config = Config()