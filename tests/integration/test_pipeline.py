"""
Integration tests for the complete ML pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
import json

from churn_prediction.data.data_loader import create_sample_data, CSVDataLoader, DataPreprocessor
from churn_prediction.features.feature_engineer import FeatureEngineer
from churn_prediction.training.trainer import ModelTrainer
from churn_prediction.evaluation.evaluator import ModelEvaluator
from churn_prediction.models.model_factory import ModelFactory

class TestEndToEndPipeline:
    """End-to-end integration tests for the ML pipeline."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_dataset(self, temp_dir):
        """Create sample dataset for testing."""
        data_file = temp_dir / "sample_data.csv"
        df = create_sample_data(data_file, n_samples=200)
        return data_file, df
    
    def test_complete_pipeline_flow(self, temp_dir, sample_dataset):
        """Test the complete pipeline from data loading to model evaluation."""
        data_file, _ = sample_dataset
        
        # Step 1: Load data
        loader = CSVDataLoader(data_file)
        data = loader.load_data()
        assert loader.validate_data(data)
        
        # Step 2: Preprocess data
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess_data(data, target_column='churn', fit_transformers=True)
        
        assert X is not None
        assert y is not None
        assert len(X) == len(data)
        assert preprocessor.is_fitted
        
        # Step 3: Feature engineering
        feature_engineer = FeatureEngineer()
        X_engineered = feature_engineer.engineer_features(X, y, fit_transformers=True)
        
        assert X_engineered is not None
        assert len(X_engineered) == len(X)
        assert feature_engineer.is_fitted
        
        # Step 4: Split data
        from churn_prediction.data.data_loader import DataSplitter
        X_train, X_test, y_train, y_test = DataSplitter.split_data(
            X_engineered, y, test_size=0.3, random_state=42
        )
        
        # Step 5: Train a simple model (no hyperparameter optimization for speed)
        model = ModelFactory.create_model('random_forest', {'n_estimators': 10, 'random_state': 42})
        model.train(X_train, y_train)
        
        assert model.is_trained
        
        # Step 6: Evaluate model
        evaluator = ModelEvaluator()
        results = evaluator.evaluate_single_model(model, X_test, y_test, 'test_model')
        
        assert 'metrics' in results
        assert 'accuracy' in results['metrics']
        assert 0 <= results['metrics']['accuracy'] <= 1
        
        # Step 7: Save and load components
        preprocessor_path = temp_dir / "preprocessor.pkl"
        feature_engineer_path = temp_dir / "feature_engineer.pkl"
        model_path = temp_dir / "model.pkl"
        
        preprocessor.save_preprocessor(preprocessor_path)
        feature_engineer.save_feature_engineer(feature_engineer_path)
        model.save_model(model_path)
        
        # Verify files exist
        assert preprocessor_path.exists()
        assert feature_engineer_path.exists()
        assert model_path.exists()
        
        # Step 8: Load and test inference
        new_preprocessor = DataPreprocessor()
        new_preprocessor.load_preprocessor(preprocessor_path)
        
        new_feature_engineer = FeatureEngineer()
        new_feature_engineer.load_feature_engineer(feature_engineer_path)
        
        from churn_prediction.models.model_factory import BaseModel
        new_model = BaseModel.load_model(model_path)
        
        # Test inference on new data
        X_new, _ = new_preprocessor.preprocess_data(data.head(5), target_column=None, fit_transformers=False)
        X_new_engineered = new_feature_engineer.engineer_features(X_new, fit_transformers=False)
        
        predictions = new_model.predict(X_new_engineered)
        probabilities = new_model.predict_proba(X_new_engineered)
        
        assert len(predictions) == 5
        assert len(probabilities) == 5
        assert probabilities.shape[1] == 2
    
    def test_multiple_models_comparison(self, temp_dir, sample_dataset):
        """Test training and comparing multiple models."""
        data_file, _ = sample_dataset
        
        # Prepare data
        loader = CSVDataLoader(data_file)
        data = loader.load_data()
        
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess_data(data, fit_transformers=True)
        
        # Small train/test split for faster testing
        from churn_prediction.data.data_loader import DataSplitter
        X_train, X_test, y_train, y_test = DataSplitter.split_data(
            X, y, test_size=0.3, random_state=42
        )
        
        # Train multiple models with simple configurations
        models = {
            'rf': ModelFactory.create_model('random_forest', {'n_estimators': 5, 'random_state': 42}),
            'xgb': ModelFactory.create_model('xgboost', {'n_estimators': 5, 'random_state': 42})
        }
        
        # Train models
        for name, model in models.items():
            model.train(X_train, y_train)
            assert model.is_trained
        
        # Evaluate models
        evaluator = ModelEvaluator()
        results = evaluator.evaluate_multiple_models(models, X_test, y_test)
        
        assert len(results) == 2
        assert 'rf' in results
        assert 'xgb' in results
        
        # Check comparison metrics
        if hasattr(evaluator, 'comparison_metrics'):
            comparison_df = evaluator.comparison_metrics
            assert len(comparison_df) == 2
            assert 'Accuracy' in comparison_df.columns
    
    def test_data_preprocessing_consistency(self, temp_dir, sample_dataset):
        """Test that preprocessing is consistent between training and inference."""
        data_file, _ = sample_dataset
        
        # Load data
        loader = CSVDataLoader(data_file)
        data = loader.load_data()
        
        # Split data before preprocessing
        train_data = data.iloc[:150]
        test_data = data.iloc[150:]
        
        # Preprocess training data
        preprocessor = DataPreprocessor()
        X_train, y_train = preprocessor.preprocess_data(train_data, fit_transformers=True)
        
        # Preprocess test data (inference mode)
        X_test, y_test = preprocessor.preprocess_data(test_data, fit_transformers=False)
        
        # Check that column names and types are consistent
        assert list(X_train.columns) == list(X_test.columns)
        assert X_train.dtypes.equals(X_test.dtypes)
        
        # Check that scaling is applied consistently
        # (Values should be different due to scaling, but structure should be same)
        assert X_train.shape[1] == X_test.shape[1]
    
    def test_feature_engineering_consistency(self, temp_dir, sample_dataset):
        """Test that feature engineering is consistent between training and inference."""
        data_file, _ = sample_dataset
        
        # Prepare data
        loader = CSVDataLoader(data_file)
        data = loader.load_data()
        
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess_data(data, fit_transformers=True)
        
        # Split processed data
        train_size = int(0.7 * len(X))
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
        
        # Feature engineering on training data
        feature_engineer = FeatureEngineer()
        X_train_engineered = feature_engineer.engineer_features(X_train, y_train, fit_transformers=True)
        
        # Feature engineering on test data (inference mode)
        X_test_engineered = feature_engineer.engineer_features(X_test, fit_transformers=False)
        
        # Check consistency
        assert list(X_train_engineered.columns) == list(X_test_engineered.columns)
        assert X_train_engineered.shape[1] == X_test_engineered.shape[1]
    
    def test_model_persistence_and_loading(self, temp_dir, sample_dataset):
        """Test that models can be saved and loaded correctly."""
        data_file, _ = sample_dataset
        
        # Prepare data and train model
        loader = CSVDataLoader(data_file)
        data = loader.load_data()
        
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess_data(data, fit_transformers=True)
        
        # Train model
        model = ModelFactory.create_model('random_forest', {'n_estimators': 5, 'random_state': 42})
        model.train(X, y)
        
        # Make initial predictions
        initial_predictions = model.predict(X)
        initial_probabilities = model.predict_proba(X)
        
        # Save model
        model_path = temp_dir / "test_model.pkl"
        model.save_model(model_path)
        
        # Load model
        from churn_prediction.models.model_factory import BaseModel
        loaded_model = BaseModel.load_model(model_path)
        
        # Make predictions with loaded model
        loaded_predictions = loaded_model.predict(X)
        loaded_probabilities = loaded_model.predict_proba(X)
        
        # Verify predictions are identical
        np.testing.assert_array_equal(initial_predictions, loaded_predictions)
        np.testing.assert_array_almost_equal(initial_probabilities, loaded_probabilities)

class TestAPIIntegration:
    """Integration tests for the API service."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    def test_api_data_models(self):
        """Test API data models and validation."""
        from churn_prediction.api.main import CustomerData, PredictionResponse
        
        # Test valid customer data
        customer_data = CustomerData(
            customer_id="C001",
            gender="Male",
            senior_citizen=0,
            partner="Yes",
            dependents="No",
            tenure=12,
            phone_service="Yes",
            internet_service="DSL",
            online_security="No",
            online_backup="No",
            device_protection="No",
            tech_support="No",
            streaming_tv="No",
            streaming_movies="No",
            contract="Month-to-month",
            paperless_billing="Yes",
            payment_method="Electronic check",
            monthly_charges=65.0,
            total_charges=780.0
        )
        
        assert customer_data.customer_id == "C001"
        assert customer_data.gender == "Male"
        assert customer_data.monthly_charges == 65.0
    
    def test_api_validation_errors(self):
        """Test API input validation."""
        from churn_prediction.api.main import CustomerData
        from pydantic import ValidationError
        
        # Test invalid gender
        with pytest.raises(ValidationError):
            CustomerData(
                customer_id="C001",
                gender="Invalid",  # Invalid gender
                senior_citizen=0,
                partner="Yes",
                dependents="No",
                tenure=12,
                phone_service="Yes",
                internet_service="DSL",
                online_security="No",
                online_backup="No",
                device_protection="No",
                tech_support="No",
                streaming_tv="No",
                streaming_movies="No",
                contract="Month-to-month",
                paperless_billing="Yes",
                payment_method="Electronic check",
                monthly_charges=65.0,
                total_charges=780.0
            )
        
        # Test negative charges
        with pytest.raises(ValidationError):
            CustomerData(
                customer_id="C001",
                gender="Male",
                senior_citizen=0,
                partner="Yes",
                dependents="No",
                tenure=12,
                phone_service="Yes",
                internet_service="DSL",
                online_security="No",
                online_backup="No",
                device_protection="No",
                tech_support="No",
                streaming_tv="No",
                streaming_movies="No",
                contract="Month-to-month",
                paperless_billing="Yes",
                payment_method="Electronic check",
                monthly_charges=-65.0,  # Negative charges
                total_charges=780.0
            )

class TestConfigurationIntegration:
    """Test configuration system integration."""
    
    def test_config_loading(self):
        """Test configuration loading and access."""
        from churn_prediction.config import config
        
        # Test that config is loaded
        assert config is not None
        assert hasattr(config, 'database')
        assert hasattr(config, 'mlflow')
        assert hasattr(config, 'training')
        
        # Test default values
        assert config.training.random_seed == 42
        assert config.training.cross_validation_folds == 5
    
    def test_config_update(self):
        """Test configuration updates."""
        from churn_prediction.config import config
        
        # Store original value
        original_seed = config.training.random_seed
        
        # Update value
        config.training.random_seed = 123
        assert config.training.random_seed == 123
        
        # Restore original value
        config.training.random_seed = original_seed