"""Binary classifiers with consistent train, predict and persistence interfaces."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


class BaseModel:
    model_type = ""

    def __init__(self, model_params=None):
        self.model_params = dict(model_params or {})
        self.model = None
        self.is_trained = False
        self.feature_names = None

    def _prepare_training(self, X, y):
        self.feature_names = list(X.columns)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Training requires both binary classes")
        return X

    def _prepare_prediction(self, X):
        if not self.is_trained:
            raise ValueError("Train or load a model before predicting")
        if list(X.columns) != self.feature_names:
            raise ValueError("Unexpected feature schema; apply fitted preprocessing and feature engineering")
        return X

    def train(self, X, y):
        self._prepare_training(X, y)
        self.model = self._build()
        self.model.fit(X, y)
        self.is_trained = True
        return self

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)

    def predict_proba(self, X):
        X = self._prepare_prediction(X)
        return self.model.predict_proba(X)

    def get_feature_importance(self):
        if not self.is_trained:
            raise ValueError("Model is not trained")
        return getattr(self.model, "feature_importances_", np.zeros(len(self.feature_names)))

    def save_model(self, path):
        if not self.is_trained:
            raise ValueError("Model is not trained")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load_model(cls, path):
        """Deserialize only artifacts from trusted training runs."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("Unexpected model artifact")
        return model


class RandomForestModel(BaseModel):
    model_type = "random_forest"

    def _build(self):
        params = {"n_estimators": 100, "random_state": 42, "n_jobs": 1}
        params.update(self.model_params)
        return RandomForestClassifier(**params)


class XGBoostModel(BaseModel):
    model_type = "xgboost"

    def _build(self):
        from xgboost import XGBClassifier
        params = {"n_estimators": 100, "random_state": 42, "n_jobs": 1,
                  "eval_metric": "logloss", "objective": "binary:logistic"}
        params.update(self.model_params)
        return XGBClassifier(**params)


class NeuralNetworkModel(BaseModel):
    model_type = "neural_network"

    def train(self, X, y):
        from tensorflow import keras
        self._prepare_training(X, y)
        params = {"hidden_layers": 2, "hidden_units": 64, "dropout_rate": .2,
                  "learning_rate": .001, "epochs": 20, "batch_size": 32, "random_state": 42}
        params.update(self.model_params)
        keras.utils.set_random_seed(params["random_state"])
        self.scaler = StandardScaler()
        train = self.scaler.fit_transform(X)
        layers = [keras.layers.Input(shape=(X.shape[1],))]
        for _ in range(params["hidden_layers"]):
            layers.extend([keras.layers.Dense(params["hidden_units"], activation="relu"),
                           keras.layers.Dropout(params["dropout_rate"])])
        layers.append(keras.layers.Dense(1, activation="sigmoid"))
        self.model = keras.Sequential(layers)
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=params["learning_rate"]),
                           loss="binary_crossentropy")
        self.model.fit(train, y.to_numpy() if hasattr(y, "to_numpy") else y,
                       batch_size=params["batch_size"], epochs=params["epochs"], verbose=0)
        self.is_trained = True
        return self

    def predict_proba(self, X):
        X = self._prepare_prediction(X)
        positive = self.model.predict(self.scaler.transform(X), verbose=0).reshape(-1)
        return np.column_stack([1 - positive, positive])


class ModelFactory:
    MODELS = {"random_forest": RandomForestModel, "xgboost": XGBoostModel,
              "neural_network": NeuralNetworkModel}

    @classmethod
    def create_model(cls, model_type, model_params=None):
        if model_type not in cls.MODELS:
            raise ValueError(f"Unsupported model type: {model_type}")
        return cls.MODELS[model_type](model_params)

    @classmethod
    def get_available_models(cls):
        return list(cls.MODELS)
