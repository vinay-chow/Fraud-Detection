"""Project configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

HISTORICAL_DATA_PATH = RAW_DATA_DIR / "creditcard.csv"
NEW_TRANSACTIONS_PATH = RAW_DATA_DIR / "new_transactions.csv"
NEW_TRANSACTION_LABELS_PATH = RAW_DATA_DIR / "new_transaction_labels.csv"
CLUSTERED_DATA_PATH = PROCESSED_DATA_DIR / "creditcard_clustered.csv"
PREDICTIONS_PATH = PROCESSED_DATA_DIR / "fraud_predictions.csv"
EVALUATION_REPORT_PATH = PROCESSED_DATA_DIR / "model_evaluation.txt"
EVALUATION_GRAPH_PATH = PROCESSED_DATA_DIR / "model_comparison.png"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
CLUSTER_PROFILES_PATH = MODELS_DIR / "cluster_profiles.pkl"
LOGISTIC_REGRESSION_PATH = MODELS_DIR / "logistic_regression.pkl"
RANDOM_FOREST_PATH = MODELS_DIR / "random_forest.pkl"

FEATURE_COLUMNS = [f"V{index}" for index in range(1, 29)] + ["Amount"]
LABEL_COLUMN = "Class"

TRAINING_SAMPLE_SIZE = 5_000
SAMPLE_RANDOM_STATE = 42
TEST_SIZE = 0.20
RANDOM_FOREST_ESTIMATORS = 200

DBSCAN_EPS = 2.0
DBSCAN_MIN_SAMPLES = 5
FRAUD_CLUSTER_MIN_COUNT = 10
FRAUD_CLUSTER_MIN_RATE = 0.50
MATCH_DISTANCE_MULTIPLIER = 1.25
