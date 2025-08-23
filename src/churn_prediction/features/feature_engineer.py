"""
Advanced feature engineering module for customer churn prediction.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures
import joblib
from pathlib import Path

from churn_prediction.utils.logger import get_logger

logger = get_logger(__name__)

class FeatureEngineer:
    """Advanced feature engineering pipeline."""
    
    def __init__(self):
        """Initialize feature engineer."""
        self.feature_selectors = {}
        self.pca_transformer = None
        self.poly_features = None
        self.selected_feature_names = None
        self.is_fitted = False
        
    def engineer_features(
        self,
        df: pd.DataFrame,
        target: Optional[pd.Series] = None,
        fit_transformers: bool = True
    ) -> pd.DataFrame:
        """Apply comprehensive feature engineering."""
        logger.info("Starting advanced feature engineering")
        
        features_df = df.copy()
        
        # Create interaction and behavioral features
        features_df = self._create_interaction_features(features_df)
        features_df = self._create_behavioral_features(features_df)
        features_df = self._create_risk_score_features(features_df)
        
        # Apply feature selection if target provided
        if target is not None:
            features_df = self._apply_feature_selection(features_df, target, fit_transformers)
        
        if fit_transformers:
            self.is_fitted = True
        
        logger.info(f"Feature engineering completed. Final shape: {features_df.shape}")
        return features_df
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between important variables."""
        # Tenure and charges interactions
        if 'tenure' in df.columns and 'monthly_charges' in df.columns:
            df['tenure_charges_interaction'] = df['tenure'] * df['monthly_charges']
        
        if 'tenure' in df.columns and 'total_charges' in df.columns:
            df['tenure_total_charges_ratio'] = df['total_charges'] / (df['tenure'] + 1)
        
        # Service combination features
        service_cols = ['phone_service', 'internet_service', 'online_security', 
                       'online_backup', 'device_protection', 'tech_support']
        available_services = [col for col in service_cols if col in df.columns]
        
        if available_services:
            df['total_services_count'] = df[available_services].sum(axis=1)
        
        return df
    
    def _create_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create behavioral pattern features."""
        # Customer lifecycle stage
        if 'tenure' in df.columns:
            df['is_new_customer'] = (df['tenure'] <= 12).astype(int)
            df['is_long_term_customer'] = (df['tenure'] >= 60).astype(int)
            df['tenure_squared'] = df['tenure'] ** 2
        
        # Revenue patterns
        if 'monthly_charges' in df.columns and 'tenure' in df.columns:
            df['revenue_per_tenure'] = df['monthly_charges'] / (df['tenure'] + 1)
        
        return df
    
    def _create_risk_score_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create risk score features based on domain knowledge."""
        df['churn_risk_score'] = 0.0
        
        # Contract risk (month-to-month is higher risk)
        if 'contract' in df.columns:
            df['churn_risk_score'] += (df['contract'] == 0) * 0.3
        
        # Tenure risk (new customers are higher risk)
        if 'tenure' in df.columns:
            df['churn_risk_score'] += (df['tenure'] < 12) * 0.25
        
        # Payment method risk
        if 'payment_method' in df.columns:
            df['churn_risk_score'] += (df['payment_method'] == 0) * 0.15
        
        # Senior citizen risk
        if 'senior_citizen' in df.columns:
            df['churn_risk_score'] += df['senior_citizen'] * 0.1
        
        df['churn_risk_score'] = np.clip(df['churn_risk_score'], 0, 1)
        return df
    
    def _apply_feature_selection(
        self,
        df: pd.DataFrame,
        target: pd.Series,
        fit_transformers: bool = True,
        k_best: int = 30
    ) -> pd.DataFrame:
        """Apply feature selection to reduce dimensionality."""
        numerical_columns = df.select_dtypes(include=[np.number]).columns
        if len(numerical_columns) == 0:
            return df
        
        if fit_transformers:
            selector = SelectKBest(score_func=mutual_info_classif, k=min(k_best, len(numerical_columns)))
            selected_features = selector.fit_transform(df[numerical_columns], target)
            
            self.feature_selectors['mutual_info'] = selector
            self.selected_feature_names = numerical_columns[selector.get_support()]
        else:
            if 'mutual_info' not in self.feature_selectors:
                return df
            
            selector = self.feature_selectors['mutual_info']
            selected_features = selector.transform(df[numerical_columns])
        
        selected_df = pd.DataFrame(
            selected_features,
            columns=self.selected_feature_names,
            index=df.index
        )
        
        # Add back non-numerical columns
        non_numerical_columns = df.select_dtypes(exclude=[np.number]).columns
        if len(non_numerical_columns) > 0:
            selected_df = pd.concat([selected_df, df[non_numerical_columns]], axis=1)
        
        logger.info(f"Selected {len(self.selected_feature_names)} features")
        return selected_df
    
    def save_feature_engineer(self, filepath: Path) -> None:
        """Save fitted feature engineer to disk."""
        if not self.is_fitted:
            raise ValueError("Feature engineer must be fitted before saving")
        
        engineer_data = {
            'feature_selectors': self.feature_selectors,
            'pca_transformer': self.pca_transformer,
            'poly_features': self.poly_features,
            'selected_feature_names': self.selected_feature_names,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(engineer_data, filepath)
        logger.info(f"Feature engineer saved to {filepath}")
    
    def load_feature_engineer(self, filepath: Path) -> None:
        """Load fitted feature engineer from disk."""
        engineer_data = joblib.load(filepath)
        
        self.feature_selectors = engineer_data['feature_selectors']
        self.pca_transformer = engineer_data['pca_transformer']
        self.poly_features = engineer_data['poly_features']
        self.selected_feature_names = engineer_data['selected_feature_names']
        self.is_fitted = engineer_data['is_fitted']
        
        logger.info(f"Feature engineer loaded from {filepath}")