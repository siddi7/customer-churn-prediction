"""
Unit tests for model components.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import os

from churn_prediction.models.model_factory import (
    ModelFactory, RandomForestModel, XGBoostModel, NeuralNetworkModel
)
from churn_prediction.training.trainer import ModelTrainer
from churn_prediction.evaluation.evaluator import ModelEvaluator

class TestModelFactory:
    """Test cases for model factory."""
    
    def test_create_random_forest_model(self):
        """Test creating Random Forest model."""
        model = ModelFactory.create_model('random_forest')
        assert isinstance(model, RandomForestModel)
        assert not model.is_trained
    
    def test_create_xgboost_model(self):
        """Test creating XGBoost model."""
        model = ModelFactory.create_model('xgboost')
        assert isinstance(model, XGBoostModel)
        assert not model.is_trained
    
    def test_create_neural_network_model(self):
        """Test creating Neural Network model."""
        model = ModelFactory.create_model('neural_network')
        assert isinstance(model, NeuralNetworkModel)
        assert not model.is_trained
    
    def test_create_model_with_params(self):
        """Test creating model with custom parameters."""
        params = {'n_estimators': 50, 'max_depth': 5}
        model = ModelFactory.create_model('random_forest', params)
        assert model.model_params['n_estimators'] == 50
        assert model.model_params['max_depth'] == 5
    
    def test_create_invalid_model(self):
        """Test creating invalid model type."""
        with pytest.raises(ValueError):
            ModelFactory.create_model('invalid_model')
    
    def test_get_available_models(self):
        """Test getting available model types."""
        models = ModelFactory.get_available_models()
        assert 'random_forest' in models
        assert 'xgboost' in models
        assert 'neural_network' in models

class TestRandomForestModel:
    """Test cases for Random Forest model."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randn(100)
        })
        y = pd.Series(np.random.choice([0, 1], 100))
        return X, y
    
    def test_train_model(self, sample_data):
        """Test training Random Forest model."""
        X, y = sample_data
        model = RandomForestModel()
        
        assert not model.is_trained
        model.train(X, y)
        assert model.is_trained
    
    def test_predict(self, sample_data):
        """Test making predictions."""
        X, y = sample_data
        model = RandomForestModel()
        model.train(X, y)
        
        predictions = model.predict(X)
        assert len(predictions) == len(X)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_predict_proba(self, sample_data):
        """Test making probability predictions."""
        X, y = sample_data
        model = RandomForestModel()
        model.train(X, y)
        
        probabilities = model.predict_proba(X)
        assert probabilities.shape == (len(X), 2)
        assert np.allclose(probabilities.sum(axis=1), 1.0)
    
    def test_predict_before_training(self, sample_data):
        """Test prediction before training raises error."""
        X, y = sample_data
        model = RandomForestModel()
        
        with pytest.raises(ValueError):
            model.predict(X)
    
    def test_get_feature_importance(self, sample_data):
        """Test getting feature importance."""
        X, y = sample_data
        model = RandomForestModel()
        model.train(X, y)
        
        importance = model.get_feature_importance()
        assert len(importance) == len(X.columns)
        assert importance.sum() <= 1.0
    
    def test_save_and_load_model(self, sample_data):
        """Test saving and loading model."""
        X, y = sample_data
        model = RandomForestModel()
        model.train(X, y)
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_file = f.name
        
        try:
            # Save model
            model.save_model(temp_file)
            
            # Load model
            loaded_model = RandomForestModel.load_model(temp_file)
            
            # Test that loaded model works
            predictions_original = model.predict(X)
            predictions_loaded = loaded_model.predict(X)
            
            np.testing.assert_array_equal(predictions_original, predictions_loaded)
        finally:
            os.unlink(temp_file)

class TestXGBoostModel:
    """Test cases for XGBoost model."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randn(100)
        })
        y = pd.Series(np.random.choice([0, 1], 100))
        return X, y
    
    def test_train_model(self, sample_data):
        """Test training XGBoost model."""
        X, y = sample_data
        model = XGBoostModel()
        
        assert not model.is_trained
        model.train(X, y)
        assert model.is_trained
    
    def test_predict(self, sample_data):
        """Test making predictions."""
        X, y = sample_data
        model = XGBoostModel()
        model.train(X, y)
        
        predictions = model.predict(X)
        assert len(predictions) == len(X)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_get_feature_importance(self, sample_data):
        """Test getting feature importance."""
        X, y = sample_data
        model = XGBoostModel()
        model.train(X, y)
        
        importance = model.get_feature_importance()
        assert len(importance) == len(X.columns)

class TestNeuralNetworkModel:
    """Test cases for Neural Network model."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randn(100)
        })
        y = pd.Series(np.random.choice([0, 1], 100))
        return X, y
    
    def test_train_model(self, sample_data):
        """Test training Neural Network model."""
        X, y = sample_data
        # Use small parameters for faster testing
        params = {
            'hidden_layers': 1,
            'hidden_units': 10,
            'epochs': 5,
            'batch_size': 32
        }
        model = NeuralNetworkModel(params)
        
        assert not model.is_trained
        model.train(X, y)
        assert model.is_trained
    
    def test_predict(self, sample_data):
        """Test making predictions."""
        X, y = sample_data
        params = {
            'hidden_layers': 1,
            'hidden_units': 10,
            'epochs': 5,
            'batch_size': 32
        }
        model = NeuralNetworkModel(params)
        model.train(X, y)
        
        predictions = model.predict(X)
        assert len(predictions) == len(X)
        assert all(pred in [0, 1] for pred in predictions)

class TestModelTrainer:
    """Test cases for model trainer."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X = pd.DataFrame({
            'feature1': np.random.randn(50),
            'feature2': np.random.randn(50),
            'feature3': np.random.randn(50)
        })
        y = pd.Series(np.random.choice([0, 1], 50))
        return X, y
    
    @patch('mlflow.start_run')
    @patch('mlflow.log_params')
    @patch('mlflow.log_metrics')
    def test_train_single_model(self, mock_log_metrics, mock_log_params, mock_start_run, sample_data):
        """Test training a single model."""
        X, y = sample_data
        trainer = ModelTrainer()
        
        # Mock MLflow run context
        mock_run = Mock()
        mock_start_run.return_value.__enter__ = Mock(return_value=mock_run)
        mock_start_run.return_value.__exit__ = Mock(return_value=None)
        
        model, scores = trainer.train_single_model('random_forest', X, y, cv_folds=2)
        
        assert model.is_trained
        assert 'cv_accuracy' in scores
        assert 'cv_roc_auc' in scores
    
    def test_get_hyperparameter_space(self, sample_data):
        """Test hyperparameter space generation."""
        trainer = ModelTrainer()
        
        # Mock Optuna trial
        trial = Mock()
        trial.suggest_int.return_value = 100
        trial.suggest_float.return_value = 0.1
        trial.suggest_categorical.return_value = 128
        
        # Test Random Forest hyperparameters
        rf_params = trainer._get_hyperparameter_space(trial, 'random_forest')
        assert 'n_estimators' in rf_params
        assert 'max_depth' in rf_params
        
        # Test XGBoost hyperparameters
        xgb_params = trainer._get_hyperparameter_space(trial, 'xgboost')
        assert 'n_estimators' in xgb_params
        assert 'learning_rate' in xgb_params
        
        # Test Neural Network hyperparameters
        nn_params = trainer._get_hyperparameter_space(trial, 'neural_network')
        assert 'hidden_layers' in nn_params
        assert 'learning_rate' in nn_params

class TestModelEvaluator:
    """Test cases for model evaluator."""
    
    @pytest.fixture
    def sample_data_and_model(self):
        """Create sample data and trained model."""
        np.random.seed(42)
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randn(100)
        })
        y = pd.Series(np.random.choice([0, 1], 100))
        
        # Train a simple model
        model = RandomForestModel({'n_estimators': 10, 'random_state': 42})
        model.train(X, y)
        
        return X, y, model
    
    def test_evaluate_single_model(self, sample_data_and_model):
        """Test evaluating a single model."""
        X, y, model = sample_data_and_model
        evaluator = ModelEvaluator()
        
        results = evaluator.evaluate_single_model(model, X, y, 'test_model')
        
        assert 'model_name' in results
        assert 'metrics' in results
        assert 'classification_report' in results
        assert 'confusion_matrix' in results
        assert results['model_name'] == 'test_model'
        
        # Check metrics
        metrics = results['metrics']
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'roc_auc' in metrics
    
    def test_calculate_metrics(self, sample_data_and_model):
        """Test metrics calculation."""
        X, y, model = sample_data_and_model
        evaluator = ModelEvaluator()
        
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1]
        
        metrics = evaluator._calculate_metrics(y, y_pred, y_pred_proba)
        
        assert 'accuracy' in metrics
        assert 'roc_auc' in metrics
        assert 'specificity' in metrics
        assert 'balanced_accuracy' in metrics
        
        # Check metric ranges
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['roc_auc'] <= 1
    
    def test_evaluate_multiple_models(self, sample_data_and_model):
        """Test evaluating multiple models."""
        X, y, model = sample_data_and_model
        evaluator = ModelEvaluator()
        
        models = {
            'model1': model,
            'model2': model  # Using same model for simplicity
        }
        
        results = evaluator.evaluate_multiple_models(models, X, y)
        
        assert len(results) == 2
        assert 'model1' in results
        assert 'model2' in results
        assert hasattr(evaluator, 'comparison_metrics')
    
    def test_get_best_model(self, sample_data_and_model):
        """Test getting best model."""
        X, y, model = sample_data_and_model
        evaluator = ModelEvaluator()
        
        # Evaluate model first
        evaluator.evaluate_single_model(model, X, y, 'test_model')
        
        best_name, best_result = evaluator.get_best_model('accuracy')
        
        assert best_name == 'test_model'
        assert 'metrics' in best_result