"""Exercise a real prediction route with fitted local artifacts and synthetic data."""
from fastapi.testclient import TestClient

from churn_prediction.api.main import ChurnPredictionAPI
from churn_prediction.config import config
from churn_prediction.data.data_loader import DataPreprocessor, create_sample_data
from churn_prediction.features.feature_engineer import FeatureEngineer
from churn_prediction.models.model_factory import ModelFactory


def test_prediction_route_and_auth(tmp_path, monkeypatch):
    monkeypatch.setattr(config.model, "registry_path", str(tmp_path / "registry"))
    monkeypatch.setattr(config.security, "secret_key", "test-only-token")
    data = create_sample_data(tmp_path / "synthetic.csv", n_samples=100)
    prep = DataPreprocessor()
    X, y = prep.preprocess_data(data, fit_transformers=True)
    engineer = FeatureEngineer()
    X = engineer.engineer_features(X, fit_transformers=True)
    model = ModelFactory.create_model("random_forest", {"n_estimators": 10})
    model.train(X, y)
    api = ChurnPredictionAPI()
    api.model = model
    api.preprocessor = prep
    api.feature_engineer = engineer
    client = TestClient(api.app)
    payload = data.drop(columns="churn").iloc[:1].to_dict("records")[0]
    assert client.post("/predict", json=payload).status_code == 401
    response = client.post("/predict", json=payload, headers={"Authorization": "Bearer test-only-token"})
    assert response.status_code == 200, response.text
    output = response.json()
    assert output["customer_id"] == payload["customer_id"]
    assert output["churn_prediction"] in {"Yes", "No"}
    assert 0 <= output["churn_probability"] <= 1
    batch = client.post("/predict/batch", json={"customers": [payload]}, headers={"Authorization": "Bearer test-only-token"})
    assert batch.status_code == 200, batch.text
    assert batch.json()["total_customers"] == 1
    client.close()
