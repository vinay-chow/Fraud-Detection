# Credit Card Fraud Detection: Three-Model Comparison

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557C)](https://matplotlib.org/)

A reproducible machine-learning project for comparing three credit-card fraud
detection approaches on the Kaggle Credit Card Fraud Detection dataset:

- **DBSCAN Cluster Matching** for an explainable unsupervised baseline
- **Logistic Regression** for high fraud recall
- **Random Forest** for strong overall classification performance

The pipeline preprocesses transactions, trains the models, predicts an untouched
held-out sample, calculates evaluation metrics, and generates a Matplotlib
dashboard.

> This repository is an educational portfolio project. It is not intended to
> make production financial decisions.

## Results Dashboard

![Fraud detection model comparison](data/processed/model_comparison.png)

## Model Comparison

The table below is generated from a held-out sample of **1,000 transactions**.
The training workflow selects 5,000 records, reserves 20% for evaluation, and
fits the models on the remaining 4,000 rows.

| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 | False Alerts | Missed Fraud |
|---|---:|---:|---:|---:|---:|---:|
| DBSCAN Cluster Matching | 90.60% | 100.00% | 4.08% | 7.84% | 0 | 94 |
| Logistic Regression | 97.50% | 82.88% | **93.88%** | 88.04% | 19 | **6** |
| Random Forest | **98.70%** | **100.00%** | 86.73% | **92.90%** | **0** | 13 |

### Interpretation

- **Logistic Regression** detects the most fraud cases and is the best choice
  when reducing missed fraud is the priority.
- **Random Forest** achieves the best accuracy and fraud F1 score without false
  alerts on this held-out sample.
- **DBSCAN Cluster Matching** is intentionally conservative. It provides useful
  cluster context, but it should not be used as the only fraud classifier.

Detailed classification reports and confusion matrices are available in
[`data/processed/model_evaluation.txt`](data/processed/model_evaluation.txt).

## Workflow

```mermaid
flowchart LR
    A["creditcard.csv"] --> B["Select 5,000 rows"]
    B --> C["80% training split"]
    B --> D["20% held-out prediction split"]
    C --> E["StandardScaler"]
    E --> F["DBSCAN Cluster Profiles"]
    E --> G["Logistic Regression"]
    E --> H["Random Forest"]
    D --> I["Predict held-out transactions"]
    F --> I
    G --> I
    H --> I
    I --> J["CSV predictions"]
    I --> K["Metrics report"]
    K --> L["Matplotlib dashboard"]
```

DBSCAN does not expose a native `predict` method. This project saves historical
non-noise cluster profiles and matches new transactions to their nearest cluster
centroid within a configurable distance threshold.

## Project Structure

```text
.
|-- data/
|   |-- raw/
|   |   |-- creditcard.csv              # Download separately from Kaggle
|   |   |-- new_transactions.csv        # Generated held-out inputs
|   |   `-- new_transaction_labels.csv  # Generated held-out labels
|   `-- processed/
|       |-- creditcard_clustered.csv     # Generated DBSCAN training output
|       |-- fraud_predictions.csv        # Generated three-model predictions
|       |-- model_evaluation.txt         # Tracked evaluation report
|       `-- model_comparison.png         # Tracked visualization
|-- models/
|   |-- scaler.pkl                       # Generated
|   |-- cluster_profiles.pkl             # Generated
|   |-- logistic_regression.pkl          # Generated
|   `-- random_forest.pkl                # Generated
|-- src/
|   |-- config.py
|   |-- data_utils.py
|   |-- train.py
|   |-- predict.py
|   `-- visualize.py
|-- tests/
|   `-- test_pipeline.py
|-- requirements.txt
`-- README.md
```

Large datasets, serialized models, generated transaction CSVs, virtual
environments, and cache directories are excluded from Git.

## Dataset Setup

Download the [Kaggle Credit Card Fraud Detection
dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), then place
the extracted file here:

```text
data/raw/creditcard.csv
```

The source CSV must contain:

```text
Time, V1, V2, ... V28, Amount, Class
```

`Class` is `0` for a normal transaction and `1` for fraud.

## Installation

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the Pipeline

```bash
python -m src.train
python -m src.predict
python -m src.visualize
```

The commands create:

| Command | Main outputs |
|---|---|
| `python -m src.train` | Scaler, model files, cluster profiles, and held-out prediction inputs |
| `python -m src.predict` | Three-model predictions and the text evaluation report |
| `python -m src.visualize` | Matplotlib comparison dashboard |

## Configuration

Tune the main settings in [`src/config.py`](src/config.py):

```python
TRAINING_SAMPLE_SIZE = 5_000
TEST_SIZE = 0.20
DBSCAN_EPS = 2.0
DBSCAN_MIN_SAMPLES = 5
FRAUD_CLUSTER_MIN_COUNT = 10
FRAUD_CLUSTER_MIN_RATE = 0.50
MATCH_DISTANCE_MULTIPLIER = 1.25
RANDOM_FOREST_ESTIMATORS = 200
```

## Tests

The smoke tests use generated transactions, so they do not require the Kaggle
dataset:

```bash
python -m unittest
```

## Notes

- Fraud detection is highly sensitive to class imbalance and business costs.
- Accuracy alone is not enough; fraud recall, precision, F1 score, and the
  confusion matrix should be considered together.
- For a production system, add cross-validation, threshold tuning, monitoring,
  and a larger supervised training strategy.
