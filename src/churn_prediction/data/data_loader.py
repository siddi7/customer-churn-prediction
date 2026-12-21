"""CSV ingestion, train-fitted preprocessing and synthetic data generation."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


def _normalize_columns(frame):
    result = frame.copy()
    aliases = {"customerid": "customer_id", "seniorcitizen": "senior_citizen",
               "phoneservice": "phone_service", "internetservice": "internet_service",
               "onlinesecurity": "online_security", "onlinebackup": "online_backup",
               "deviceprotection": "device_protection", "techsupport": "tech_support",
               "streamingtv": "streaming_tv", "streamingmovies": "streaming_movies",
               "paperlessbilling": "paperless_billing", "paymentmethod": "payment_method",
               "monthlycharges": "monthly_charges", "totalcharges": "total_charges",
               "multiplelines": "multiple_lines"}
    result.columns = [aliases.get(str(c).strip().lower(), str(c).strip().lower().replace(" ", "_"))
                      for c in result.columns]
    if result.columns.duplicated().any():
        raise ValueError("Column names become ambiguous after normalization")
    return result


class DataLoader:
    def __init__(self, path):
        self.path = Path(path)

    def load_data(self):
        raise NotImplementedError

    @staticmethod
    def validate_data(data):
        return (
            not data.empty
            and {"customer_id", "tenure", "monthly_charges", "total_charges", "churn"}.issubset(data.columns)
            and data["customer_id"].notna().all()
            and not data["customer_id"].duplicated().any()
            and data["churn"].astype(str).str.lower().isin(["yes", "no", "0", "1"]).all()
        )


class CSVDataLoader(DataLoader):
    def load_data(self):
        return _normalize_columns(pd.read_csv(self.path))


class DataPreprocessor:
    """Fit on training rows; retain physical units for downstream feature engineering."""
    def __init__(self):
        self.scalers = {}  # Historical interface name: numeric imputers, not scalers.
        self.encoders = {}
        self.feature_names = []
        self.is_fitted = False

    def preprocess_data(self, data, target_column="churn", fit_transformers=True):
        frame = _normalize_columns(data)
        y = None
        if target_column is not None and target_column in frame:
            raw = frame[target_column].astype(str).str.strip().str.lower()
            y = raw.map({"yes": 1, "no": 0, "1": 1, "0": 0})
            if y.isna().any():
                raise ValueError("Churn target must contain Yes/No or 0/1")
            y = y.astype(int)
        X = frame.drop(columns=["customer_id", "churn"] + ([target_column] if target_column else []),
                       errors="ignore")
        # Avoid sensitive demographics and identifier-driven predictions in the demo.
        X = X.drop(columns=["gender", "senior_citizen"], errors="ignore")
        if fit_transformers:
            self.feature_names = list(X.columns)
            self.scalers, self.encoders = {}, {}
        elif not self.is_fitted:
            raise ValueError("Fit preprocessor on training rows before inference")
        X = X.reindex(columns=self.feature_names)
        output = pd.DataFrame(index=X.index)
        for name in self.feature_names:
            values = X[[name]]
            if fit_transformers:
                numeric = name in {"tenure", "monthly_charges", "total_charges"} or pd.api.types.is_numeric_dtype(values[name])
                if numeric:
                    self.scalers[name] = SimpleImputer(strategy="median", keep_empty_features=True)
                else:
                    categories = [["No", "Yes", "No internet service", "No phone service", "__missing__"]] if name in {
                        "phone_service", "online_security", "online_backup", "device_protection", "tech_support",
                        "streaming_tv", "streaming_movies", "partner", "dependents", "paperless_billing"
                    } else "auto"
                    self.encoders[name] = OrdinalEncoder(categories=categories, handle_unknown="use_encoded_value", unknown_value=-1)
            if name in self.scalers:
                number = values.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                transformer = self.scalers[name]
                result = transformer.fit_transform(number) if fit_transformers else transformer.transform(number)
            else:
                categorical = values.astype("string").fillna("__missing__").astype(str)
                transformer = self.encoders[name]
                result = transformer.fit_transform(categorical) if fit_transformers else transformer.transform(categorical)
            output[name] = result[:, 0].astype(float)
        if fit_transformers:
            self.is_fitted = True
        return output, y

    def save_preprocessor(self, path):
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    def load_preprocessor(self, path):
        # Load only trusted artifacts created by this pipeline.
        saved = joblib.load(path)
        if not isinstance(saved, DataPreprocessor):
            raise ValueError("Unexpected preprocessor artifact")
        self.__dict__.update(saved.__dict__)


class DataSplitter:
    @staticmethod
    def split_data(X, y, test_size=0.2, random_state=42, stratify=True):
        return train_test_split(X, y, test_size=test_size, random_state=random_state,
                                stratify=y if stratify else None)


def create_sample_data(path, n_samples=1000, random_state=42):
    """Create reproducible fictional telecom records, not real customer data."""
    if n_samples < 2:
        raise ValueError("Generate at least two customer rows")
    rng = np.random.default_rng(random_state)
    n = n_samples
    yes_no = lambda: rng.choice(["Yes", "No"], n)
    tenure = rng.integers(1, 73, n)
    charges = rng.uniform(25, 110, n).round(2)
    contracts = rng.choice(["Month-to-month", "One year", "Two year"], n)
    support = yes_no()
    logits = -0.6 + 1.4 * (contracts == "Month-to-month") - .035 * tenure + .016 * (charges - 60) + .5 * (support == "No")
    churn = rng.random(n) < 1 / (1 + np.exp(-logits))
    df = pd.DataFrame({
        "customer_id": [f"DEMO{i:06d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n), "senior_citizen": rng.integers(0, 2, n),
        "partner": yes_no(), "dependents": yes_no(), "tenure": tenure,
        "phone_service": yes_no(), "internet_service": rng.choice(["DSL", "Fiber optic", "No"], n),
        "online_security": yes_no(), "online_backup": yes_no(), "device_protection": yes_no(),
        "tech_support": support, "streaming_tv": yes_no(), "streaming_movies": yes_no(),
        "contract": contracts, "paperless_billing": yes_no(),
        "payment_method": rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n),
        "monthly_charges": charges, "total_charges": (charges * tenure).round(2),
        "churn": np.where(churn, "Yes", "No"),
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
