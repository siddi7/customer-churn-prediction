# Customer Churn Prediction

A Python machine learning portfolio project for estimating telecom customer churn. The repository includes data ingestion, train-fitted preprocessing, feature engineering, model comparison, experiment-tracking code and a FastAPI prototype.

## Reproducible public demo

Python 3.10 recommended. No customer records, cloud credentials or tracking server are required for the offline smoke test.

```bash
git clone https://github.com/siddi7/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
# Activate: source .venv/bin/activate (Windows: .venv\Scripts\activate)
python -m pip install -r requirements-demo.txt
python -m pytest tests/test_public_demo.py -q
```

The smoke test generates 300 **fictional** telecom rows with a fixed random seed, holds out 25% before preprocessing, fits Random Forest, validates prediction probabilities and reloads saved artifacts. It also applies and reloads the feature-engineering pipeline. The synthetic labels are generated from a simple probabilistic model; performance on them does not establish real-world accuracy.

## Design

```mermaid
flowchart LR
    A[CSV or synthetic records] --> B[Stratified split]
    B --> C[Train-fitted preprocessing]
    C --> D[Feature engineering]
    D --> E[Classifier]
    E --> F[Held-out evaluation]
    E --> G[Persist model and transforms]
    G --> H[Inference prototype]
```

- **Data:** missing-value handling, deterministic category handling and stable inference schemas; customer identifiers and sensitive demographic fields are excluded from the reconstructed demo pipeline.
- **Models:** Random Forest, XGBoost and Keras binary neural network behind a common model interface.
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC and confusion matrix code in the existing evaluation module.
- **Engineering:** optimization with Optuna, experiment logging with MLflow, API and container configuration.

## Repository layout

```
src/churn_prediction/
  data/                 CSV ingestion and preprocessing
  features/             Feature engineering
  models/               Classifier implementations
  training/             Training and optimization
  evaluation/           Metrics and visualization
  api/                  FastAPI prototype
  mlops/                Experiment and model registry code
tests/                  Tests, including independent offline smoke test
```

The missing data loader and model factory were reconstructed from existing interfaces and tests; no unpublished original implementation or customer dataset was recovered. The full MLflow, API, neural network and deployment workflows are experimental and need integration verification. The Actions workflow includes a separate broader unit/integration job. Install the test dependencies with `python -m pip install -r requirements-integration.txt` to run `python -m pytest tests/ -q`. Install the broader dependencies with `python -m pip install -r requirements.txt` if exploring those components. Use only trusted serialized models and never deploy the prototype with default or placeholder credentials.

There are no independently verified production, benchmark or coverage claims. The offline smoke workflow reports its actual status in the Actions tab.
