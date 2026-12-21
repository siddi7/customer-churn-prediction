"""Customer churn prediction prototype. Heavy components are imported on demand."""
__version__ = "1.0.0"


def __getattr__(name):
    from importlib import import_module
    exports = {"ModelFactory": "models.model_factory", "DataLoader": "data.data_loader", "FeatureEngineer": "features.feature_engineer", "ModelTrainer": "training.trainer", "ModelEvaluator": "evaluation.evaluator"}
    if name not in exports:
        raise AttributeError(name)
    return getattr(import_module(f"churn_prediction.{exports[name]}"), name)
