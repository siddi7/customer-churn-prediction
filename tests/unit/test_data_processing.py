"""
Unit tests for data processing modules.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os

from churn_prediction.data.data_loader import (
    CSVDataLoader, DataPreprocessor, DataSplitter, create_sample_data
)
from churn_prediction.features.feature_engineer import FeatureEngineer

class TestCSVDataLoader:
    """Test cases for CSV data loader."""
    
    def test_load_valid_csv(self):
        """Test loading valid CSV data."""
        # Create temporary CSV file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("customer_id,tenure,monthly_charges,total_charges,gender,senior_citizen,partner,dependents,phone_service,internet_service,contract,churn\n")
            f.write("C001,12,65.0,780.0,Male,0,Yes,No,Yes,DSL,Month-to-month,No\n")
            f.write("C002,24,85.0,2040.0,Female,1,No,Yes,Yes,Fiber optic,One year,Yes\n")
            temp_file = f.name
        
        try:
            loader = CSVDataLoader(temp_file)
            data = loader.load_data()
            
            assert len(data) == 2
            assert 'customer_id' in data.columns
            assert 'churn' in data.columns
            assert loader.validate_data(data)
        finally:
            os.unlink(temp_file)
    
    def test_validate_data_missing_columns(self):
        """Test data validation with missing columns."""
        # Create data with missing required columns
        data = pd.DataFrame({
            'customer_id': ['C001', 'C002'],
            'tenure': [12, 24],
            'monthly_charges': [65.0, 85.0]
            # Missing required columns
        })
        
        loader = CSVDataLoader("dummy_path")
        assert not loader.validate_data(data)
    
    def test_validate_empty_data(self):
        """Test data validation with empty dataframe."""
        data = pd.DataFrame()
        loader = CSVDataLoader("dummy_path")
        assert not loader.validate_data(data)

class TestDataPreprocessor:
    """Test cases for data preprocessor."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'customer_id': ['C001', 'C002', 'C003'],
            'gender': ['Male', 'Female', 'Male'],
            'senior_citizen': [0, 1, 0],
            'partner': ['Yes', 'No', 'Yes'],
            'dependents': ['No', 'Yes', 'No'],
            'tenure': [12, 24, 6],
            'phone_service': ['Yes', 'Yes', 'No'],
            'internet_service': ['DSL', 'Fiber optic', 'No'],
            'contract': ['Month-to-month', 'One year', 'Month-to-month'],
            'monthly_charges': [65.0, 85.0, 25.0],
            'total_charges': ['780.0', '2040.0', '150.0'],
            'churn': ['No', 'Yes', 'No']
        })
    
    def test_preprocess_data_with_fit(self, sample_data):
        """Test data preprocessing with fitting transformers."""
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess_data(sample_data, fit_transformers=True)
        
        assert X is not None
        assert y is not None
        assert len(X) == len(sample_data)
        assert preprocessor.is_fitted
        assert 'total_charges' in X.columns  # Should be converted to numeric
    
    def test_preprocess_data_without_fit(self, sample_data):
        """Test data preprocessing without fitting (inference mode)."""
        preprocessor = DataPreprocessor()
        
        # First fit the preprocessor
        X_train, y_train = preprocessor.preprocess_data(sample_data, fit_transformers=True)
        
        # Then use it for inference
        X_test, y_test = preprocessor.preprocess_data(sample_data, fit_transformers=False)
        
        assert X_test is not None
        assert y_test is not None
        assert X_test.shape == X_train.shape
    
    def test_handle_missing_values(self, sample_data):
        """Test missing value handling."""
        # Add missing values
        sample_data.loc[0, 'monthly_charges'] = np.nan
        sample_data.loc[1, 'gender'] = np.nan
        
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess_data(sample_data, fit_transformers=True)
        
        # Check that missing values are handled
        assert not X.isnull().any().any()
    
    def test_save_and_load_preprocessor(self, sample_data):
        """Test saving and loading preprocessor."""
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess_data(sample_data, fit_transformers=True)
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_file = f.name
        
        try:
            # Save preprocessor
            preprocessor.save_preprocessor(temp_file)
            
            # Load preprocessor
            new_preprocessor = DataPreprocessor()
            new_preprocessor.load_preprocessor(temp_file)
            
            assert new_preprocessor.is_fitted
            assert len(new_preprocessor.scalers) > 0
            assert len(new_preprocessor.encoders) > 0
        finally:
            os.unlink(temp_file)

class TestDataSplitter:
    """Test cases for data splitter."""
    
    def test_split_data(self):
        """Test data splitting functionality."""
        # Create sample data
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100)
        })
        y = pd.Series(np.random.choice([0, 1], 100))
        
        X_train, X_test, y_train, y_test = DataSplitter.split_data(
            X, y, test_size=0.3, random_state=42
        )
        
        assert len(X_train) == 70
        assert len(X_test) == 30
        assert len(y_train) == 70
        assert len(y_test) == 30
    
    def test_split_data_stratified(self):
        """Test stratified splitting."""
        # Create imbalanced data
        X = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100)
        })
        y = pd.Series([0] * 80 + [1] * 20)  # 80% class 0, 20% class 1
        
        X_train, X_test, y_train, y_test = DataSplitter.split_data(
            X, y, test_size=0.3, stratify=True, random_state=42
        )
        
        # Check that class distribution is preserved
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()
        original_ratio = y.mean()
        
        assert abs(train_ratio - original_ratio) < 0.05
        assert abs(test_ratio - original_ratio) < 0.05

class TestFeatureEngineer:
    """Test cases for feature engineer."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'tenure': [12, 24, 6, 36],
            'monthly_charges': [65.0, 85.0, 25.0, 75.0],
            'total_charges': [780.0, 2040.0, 150.0, 2700.0],
            'contract': [0, 1, 0, 2],  # Encoded categorical
            'senior_citizen': [0, 1, 0, 1],
            'payment_method': [0, 1, 0, 2],  # Encoded categorical
            'phone_service': [1, 1, 0, 1],
            'internet_service': [1, 2, 0, 1]
        })
    
    @pytest.fixture
    def sample_target(self):
        """Create sample target for testing."""
        return pd.Series([0, 1, 0, 1])
    
    def test_engineer_features_with_fit(self, sample_data, sample_target):
        """Test feature engineering with fitting."""
        engineer = FeatureEngineer()
        X_engineered = engineer.engineer_features(
            sample_data, sample_target, fit_transformers=True
        )
        
        assert X_engineered is not None
        assert len(X_engineered) == len(sample_data)
        assert engineer.is_fitted
        
        # Check that new features are created
        assert 'tenure_charges_interaction' in X_engineered.columns
        assert 'churn_risk_score' in X_engineered.columns
    
    def test_create_interaction_features(self, sample_data):
        """Test interaction feature creation."""
        engineer = FeatureEngineer()
        result = engineer._create_interaction_features(sample_data)
        
        assert 'tenure_charges_interaction' in result.columns
        assert 'tenure_total_charges_ratio' in result.columns
        
        # Check interaction calculation
        expected_interaction = sample_data['tenure'] * sample_data['monthly_charges']
        assert result['tenure_charges_interaction'].equals(expected_interaction)
    
    def test_create_risk_score_features(self, sample_data):
        """Test risk score feature creation."""
        engineer = FeatureEngineer()
        result = engineer._create_risk_score_features(sample_data)
        
        assert 'churn_risk_score' in result.columns
        assert result['churn_risk_score'].min() >= 0
        assert result['churn_risk_score'].max() <= 1
    
    def test_feature_selection(self, sample_data, sample_target):
        """Test feature selection functionality."""
        engineer = FeatureEngineer()
        result = engineer._apply_feature_selection(
            sample_data, sample_target, fit_transformers=True, k_best=3
        )
        
        # Should select top 3 features
        numerical_cols = sample_data.select_dtypes(include=[np.number]).columns
        expected_features = min(3, len(numerical_cols))
        actual_numerical_features = len(result.select_dtypes(include=[np.number]).columns)
        
        assert actual_numerical_features <= expected_features
        assert hasattr(engineer, 'selected_feature_names')
    
    def test_save_and_load_feature_engineer(self, sample_data, sample_target):
        """Test saving and loading feature engineer."""
        engineer = FeatureEngineer()
        X_engineered = engineer.engineer_features(
            sample_data, sample_target, fit_transformers=True
        )
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_file = Path(f.name)
        
        try:
            # Save feature engineer
            engineer.save_feature_engineer(temp_file)
            
            # Load feature engineer
            new_engineer = FeatureEngineer()
            new_engineer.load_feature_engineer(temp_file)
            
            assert new_engineer.is_fitted
        finally:
            os.unlink(temp_file)

class TestCreateSampleData:
    """Test cases for sample data creation."""
    
    def test_create_sample_data(self):
        """Test sample data creation."""
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            temp_file = f.name
        
        try:
            # Create sample data
            df = create_sample_data(temp_file, n_samples=100)
            
            assert len(df) == 100
            assert 'customer_id' in df.columns
            assert 'churn' in df.columns
            assert df['churn'].isin(['Yes', 'No']).all()
            
            # Check that file was created
            assert Path(temp_file).exists()
            
            # Load and verify file content
            loaded_df = pd.read_csv(temp_file)
            assert len(loaded_df) == 100
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)