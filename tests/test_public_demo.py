"""Offline smoke test for the restored data/model modules and held-out evaluation."""
import numpy as np
from sklearn.metrics import roc_auc_score

from churn_prediction.data.data_loader import CSVDataLoader, DataPreprocessor, DataSplitter, create_sample_data
from churn_prediction.models.model_factory import BaseModel, ModelFactory
from churn_prediction.features.feature_engineer import FeatureEngineer


def test_reproducible_holdout_and_persistence(tmp_path):
    file = tmp_path / "fictional.csv"
    create_sample_data(file, n_samples=300)
    loader = CSVDataLoader(file)
    data = loader.load_data()
    assert loader.validate_data(data)
    train, test, _, _ = DataSplitter.split_data(data, data["churn"], test_size=.25)
    preprocessor = DataPreprocessor()
    X_train, y_train = preprocessor.preprocess_data(train, fit_transformers=True)
    X_test, y_test = preprocessor.preprocess_data(test, fit_transformers=False)
    assert list(X_train.columns) == list(X_test.columns)
    assert not {"customer_id", "churn", "gender", "senior_citizen"} & set(X_train.columns)
    engineer = FeatureEngineer()
    X_train = engineer.engineer_features(X_train, fit_transformers=True)
    X_test = engineer.engineer_features(X_test, fit_transformers=False)
    assert list(X_train.columns) == list(X_test.columns)
    assert np.isfinite(X_test.to_numpy()).all()
    engineer.save_feature_engineer(tmp_path / "features.pkl")
    model = ModelFactory.create_model("random_forest", {"n_estimators": 20})
    model.train(X_train, y_train)
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(test), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert 0 <= roc_auc_score(y_test, proba[:, 1]) <= 1
    model.save_model(tmp_path / "model.pkl")
    preprocessor.save_preprocessor(tmp_path / "prep.pkl")
    restored = BaseModel.load_model(tmp_path / "model.pkl")
    new_preprocessor = DataPreprocessor()
    new_preprocessor.load_preprocessor(tmp_path / "prep.pkl")
    unseen, _ = new_preprocessor.preprocess_data(test.drop(columns="churn"), target_column=None, fit_transformers=False)
    new_engineer = FeatureEngineer()
    new_engineer.load_feature_engineer(tmp_path / "features.pkl")
    unseen = new_engineer.engineer_features(unseen, fit_transformers=False)
    np.testing.assert_allclose(restored.predict_proba(unseen), proba)
