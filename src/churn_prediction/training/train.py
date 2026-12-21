"""
Main training script for the customer churn prediction pipeline.
"""

import click
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import joblib
import yaml

from churn_prediction.config import config
from churn_prediction.data.data_loader import CSVDataLoader, DataPreprocessor, DataSplitter, create_sample_data
from churn_prediction.features.feature_engineer import FeatureEngineer
from churn_prediction.training.trainer import ModelTrainer
from churn_prediction.evaluation.evaluator import ModelEvaluator
from churn_prediction.mlops.pipeline import MLOpsPipeline
from churn_prediction.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

def run_complete_pipeline(
    data_path: Optional[str] = None,
    output_dir: str = "./outputs",
    config_path: Optional[str] = None,
    optimize_hyperparams: bool = True,
    create_sample: bool = False
) -> Dict[str, Any]:
    """Run the complete ML pipeline."""
    
    # Setup logging
    setup_logging(log_level="INFO", log_file=Path(output_dir) / "logs" / "training.log")
    
    logger.info("Starting complete ML pipeline")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load or create data
    if create_sample or data_path is None:
        logger.info("Creating sample data")
        data_path = output_dir / "data" / "sample_churn_data.csv"
        create_sample_data(data_path, n_samples=10000)
    
    # Step 2: Load data
    logger.info(f"Loading data from {data_path}")
    data_loader = CSVDataLoader(data_path)
    data = data_loader.load_data()
    
    if not data_loader.validate_data(data):
        raise ValueError("Data validation failed")
    
    # Split raw records before fitting any transforms to protect the held-out set.
    raw_train, raw_test, _, _ = DataSplitter.split_data(
        data, data["churn"], test_size=config.training.train_test_split,
        random_state=config.training.random_seed
    )
    preprocessor = DataPreprocessor()
    X_train, y_train = preprocessor.preprocess_data(raw_train, fit_transformers=True)
    X_test, y_test = preprocessor.preprocess_data(raw_test, fit_transformers=False)
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    preprocessor.save_preprocessor(models_dir / "preprocessor.pkl")

    feature_engineer = FeatureEngineer()
    # Keep the deterministic engineered features; avoid target-driven selection
    # before internal model-selection cross-validation.
    X_train = feature_engineer.engineer_features(X_train, fit_transformers=True)
    X_test = feature_engineer.engineer_features(X_test, fit_transformers=False)
    feature_engineer.save_feature_engineer(models_dir / "feature_engineer.pkl")

    # Step 6: Train models
    logger.info("Training models")
    trainer = ModelTrainer()
    
    if optimize_hyperparams:
        logger.info("Running hyperparameter optimization")
        training_results = trainer.train_all_models(
            X_train, y_train,
            optimize_hyperparams=True,
            n_trials=30
        )
    else:
        logger.info("Training with default parameters")
        training_results = trainer.train_all_models(
            X_train, y_train,
            optimize_hyperparams=False
        )
    
    # Step 7: Evaluate models
    logger.info("Evaluating models")
    evaluator = ModelEvaluator()
    
    # Extract models for evaluation
    models = {name: result[0] for name, result in training_results.items()}
    if not models:
        raise RuntimeError('No model completed training')
    evaluation_results = evaluator.evaluate_multiple_models(models, X_test, y_test)
    
    # Step 8: Save results
    logger.info("Saving results")
    
    # Save models
    models_dir = output_dir / "models"
    trainer.save_best_models(models_dir)
    
    # Save evaluation results
    evaluation_dir = output_dir / "evaluation"
    evaluator.save_evaluation_report(evaluation_dir)
    
    # Save training results summary
    results_summary = {
        "dataset_info": {
            "total_samples": len(data),
            "features": list(X_train.columns),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "churn_rate": float(data["churn"].astype(str).str.lower().isin(["yes", "1"]).mean())
        },
        "model_results": {
            name: {
                "hyperparameters": result[1],
                "cv_scores": result[2]
            }
            for name, result in training_results.items()
        },
        "best_model": evaluator.get_best_model()[0],
        "evaluation_summary": evaluator.comparison_metrics.to_dict('records') if hasattr(evaluator, 'comparison_metrics') else None
    }
    
    with open(output_dir / "results_summary.yaml", 'w') as f:
        yaml.dump(results_summary, f, default_flow_style=False)
    
    # Print summary
    evaluator.print_summary()
    
    logger.info("Pipeline completed successfully")
    return results_summary

@click.group()
def cli():
    """Customer Churn Prediction ML Pipeline CLI."""
    pass

@cli.command()
@click.option('--data-path', '-d', help='Path to training data CSV file')
@click.option('--output-dir', '-o', default='./outputs', help='Output directory for results')
@click.option('--config-path', '-c', help='Path to configuration YAML file')
@click.option('--optimize/--no-optimize', default=True, help='Run hyperparameter optimization')
@click.option('--sample/--no-sample', default=False, help='Create and use sample data')
def train(data_path, output_dir, config_path, optimize, sample):
    """Train the churn prediction models."""
    try:
        results = run_complete_pipeline(
            data_path=data_path,
            output_dir=output_dir,
            config_path=config_path,
            optimize_hyperparams=optimize,
            create_sample=sample
        )
        click.echo("Training completed successfully!")
        click.echo(f"Results saved to: {output_dir}")
        
    except Exception as e:
        click.echo(f"Training failed: {str(e)}")
        raise

@cli.command()
@click.option('--model-path', '-m', required=True, help='Path to trained model')
@click.option('--data-path', '-d', required=True, help='Path to input data CSV')
@click.option('--output-path', '-o', default='predictions.csv', help='Output predictions CSV')
def predict(model_path, data_path, output_path):
    """Make predictions using a trained model."""
    try:
        # Load model and preprocessor
        model = joblib.load(model_path)
        preprocessor_path = Path(model_path).parent / "preprocessor.pkl"
        
        if preprocessor_path.exists():
            preprocessor = joblib.load(preprocessor_path)
        else:
            raise FileNotFoundError("Preprocessor not found")
        
        # Load data
        data = pd.read_csv(data_path)
        
        # Preprocess
        X, _ = preprocessor.preprocess_data(data, target_column=None, fit_transformers=False)
        
        feature_engineer = FeatureEngineer()
        feature_engineer.load_feature_engineer(Path(model_path).parent / 'feature_engineer.pkl')
        X = feature_engineer.engineer_features(X, fit_transformers=False)

        # Make predictions
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]
        
        # Save results
        results = data.copy()
        results['churn_prediction'] = ['Yes' if p == 1 else 'No' for p in predictions]
        results['churn_probability'] = probabilities
        
        results.to_csv(output_path, index=False)
        click.echo(f"Predictions saved to: {output_path}")
        
    except Exception as e:
        click.echo(f"Prediction failed: {str(e)}")
        raise

@cli.command()
@click.option('--host', default='0.0.0.0', help='API host')
@click.option('--port', default=8000, help='API port')
@click.option('--workers', default=1, help='Number of workers')
def serve(host, port, workers):
    """Start the API server."""
    try:
        from churn_prediction.api.main import api
        api.run(host=host, port=port, workers=workers)
    except Exception as e:
        click.echo(f"Failed to start server: {str(e)}")
        raise

@cli.command()
@click.option('--output-dir', '-o', default='./sample_data', help='Output directory for sample data')
@click.option('--samples', '-n', default=10000, help='Number of samples to generate')
def create_sample_data_cmd(output_dir, samples):
    """Create sample dataset for testing."""
    try:
        output_path = Path(output_dir) / "churn_data.csv"
        create_sample_data(output_path, n_samples=samples)
        click.echo(f"Sample data created: {output_path}")
    except Exception as e:
        click.echo(f"Failed to create sample data: {str(e)}")
        raise

@cli.command()
def test_pipeline():
    """Run a quick test of the entire pipeline with sample data."""
    try:
        click.echo("Running pipeline test with sample data...")
        results = run_complete_pipeline(
            data_path=None,
            output_dir="./test_outputs",
            optimize_hyperparams=False,
            create_sample=True
        )
        click.echo("Pipeline test completed successfully!")
        click.echo("Test results saved to: ./test_outputs")
    except Exception as e:
        click.echo(f"Pipeline test failed: {str(e)}")
        raise

def main():
    """Main entry point."""
    cli()

if __name__ == "__main__":
    main()