"""Predict fraud labels by matching transactions to saved cluster profiles."""

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (
    CLUSTER_PROFILES_PATH,
    EVALUATION_REPORT_PATH,
    FEATURE_COLUMNS,
    MATCH_DISTANCE_MULTIPLIER,
    LOGISTIC_REGRESSION_PATH,
    NEW_TRANSACTION_LABELS_PATH,
    NEW_TRANSACTIONS_PATH,
    PREDICTIONS_PATH,
    RANDOM_FOREST_PATH,
    SCALER_PATH,
)
from src.data_utils import ensure_output_directories, load_csv


def match_transactions(
    scaled_features: np.ndarray,
    cluster_profiles: dict[str, Any],
) -> pd.DataFrame:
    """Match each transaction to its nearest saved historical cluster."""
    profiles = cluster_profiles["profiles"]
    if not profiles:
        raise ValueError(
            "Training produced no non-noise DBSCAN clusters. "
            "Tune DBSCAN_EPS or DBSCAN_MIN_SAMPLES and train again."
        )

    centroids = np.stack([profile["centroid"] for profile in profiles])
    distances = np.linalg.norm(
        scaled_features[:, np.newaxis, :] - centroids[np.newaxis, :, :],
        axis=2,
    )
    nearest_indices = distances.argmin(axis=1)
    nearest_distances = distances[np.arange(len(scaled_features)), nearest_indices]

    rows = []
    for profile_index, distance in zip(nearest_indices, nearest_distances):
        profile = profiles[profile_index]
        threshold = profile["radius"] * MATCH_DISTANCE_MULTIPLIER
        is_close_match = distance <= threshold
        is_fraud = profile["is_fraud_dominant"] and is_close_match
        rows.append(
            {
                "Matched_Cluster": profile["cluster_id"],
                "Distance_To_Cluster": float(distance),
                "Match_Threshold": float(threshold),
                "Is_Close_Match": bool(is_close_match),
                "DBSCAN_Cluster_Prediction": "Fraud" if is_fraud else "Normal",
            }
        )
    return pd.DataFrame(rows)


def save_evaluation_report(predictions: pd.DataFrame) -> None:
    """Save metrics when labels are available for the predicted transactions."""
    if not NEW_TRANSACTION_LABELS_PATH.exists():
        print(
            f"\nSkipped evaluation: labels file not found at "
            f"{NEW_TRANSACTION_LABELS_PATH}"
        )
        return

    labels = load_csv(NEW_TRANSACTION_LABELS_PATH, ["Class"])
    if len(labels) != len(predictions):
        raise ValueError(
            f"{NEW_TRANSACTION_LABELS_PATH} has {len(labels)} rows, but "
            f"{PREDICTIONS_PATH} has {len(predictions)} rows."
        )
    invalid_classes = sorted(set(labels["Class"].unique()) - {0, 1})
    if invalid_classes:
        raise ValueError(
            f"{NEW_TRANSACTION_LABELS_PATH} has invalid Class values: "
            f"{invalid_classes}"
        )

    actual_classes = labels["Class"].to_numpy()
    model_columns = {
        "DBSCAN Cluster Matching": "DBSCAN_Cluster_Prediction",
        "Logistic Regression": "Logistic_Regression_Prediction",
        "Random Forest": "Random_Forest_Prediction",
    }
    report_sections = []
    comparison_rows = []
    for model_name, prediction_column in model_columns.items():
        predicted_classes = predictions[prediction_column].map(
            {"Normal": 0, "Fraud": 1}
        )
        evaluation_report = classification_report(
            actual_classes,
            predicted_classes,
            digits=4,
            zero_division=0,
        )
        evaluation_matrix = confusion_matrix(actual_classes, predicted_classes)
        fraud_precision, fraud_recall, fraud_f1, _ = precision_recall_fscore_support(
            actual_classes,
            predicted_classes,
            labels=[1],
            average=None,
            zero_division=0,
        )
        true_normal, false_fraud, missed_fraud, detected_fraud = (
            evaluation_matrix.ravel()
        )
        comparison_rows.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(actual_classes, predicted_classes),
                "fraud_precision": fraud_precision[0],
                "fraud_recall": fraud_recall[0],
                "fraud_f1": fraud_f1[0],
                "false_fraud": false_fraud,
                "missed_fraud": missed_fraud,
            }
        )
        report_sections.append(
            f"{model_name}\n"
            f"{'-' * len(model_name)}\n\n"
            "Classification report:\n"
            f"{evaluation_report}\n"
            "Confusion matrix:\n"
            "Rows = actual class, columns = predicted class\n"
            "[[true normal, false fraud],\n"
            " [missed fraud, detected fraud]]\n"
            f"{evaluation_matrix}\n"
        )
        print(f"\n{model_name} evaluation:")
        print(evaluation_report)
        print("Confusion matrix:")
        print(evaluation_matrix)

    comparison_table = [
        "Model Comparison",
        "----------------",
        "",
        "| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 | False Fraud Alerts | Missed Fraud |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        comparison_table.append(
            f"| {row['model']} "
            f"| {row['accuracy']:.4f} "
            f"| {row['fraud_precision']:.4f} "
            f"| {row['fraud_recall']:.4f} "
            f"| {row['fraud_f1']:.4f} "
            f"| {row['false_fraud']} "
            f"| {row['missed_fraud']} |"
        )
    comparison_text = "\n".join(comparison_table)
    print(f"\n{comparison_text}")

    ensure_output_directories(EVALUATION_REPORT_PATH)
    EVALUATION_REPORT_PATH.write_text(
        "Fraud Detection Prediction Evaluation\n"
        "=====================================\n\n"
        f"Predicted transactions: {len(predictions)} rows\n\n"
        f"{comparison_text}\n\n"
        + "\n".join(report_sections),
        encoding="utf-8",
    )
    print(f"\nSaved evaluation report to {EVALUATION_REPORT_PATH}")


def predict() -> None:
    """Run the complete prediction pipeline."""
    dataframe = load_csv(NEW_TRANSACTIONS_PATH, FEATURE_COLUMNS)
    if (
        not SCALER_PATH.exists()
        or not LOGISTIC_REGRESSION_PATH.exists()
        or not RANDOM_FOREST_PATH.exists()
        or not CLUSTER_PROFILES_PATH.exists()
    ):
        raise FileNotFoundError(
            "Saved model files are missing. Run `python -m src.train` first."
        )

    scaler = joblib.load(SCALER_PATH)
    logistic_regression = joblib.load(LOGISTIC_REGRESSION_PATH)
    random_forest = joblib.load(RANDOM_FOREST_PATH)
    cluster_profiles = joblib.load(CLUSTER_PROFILES_PATH)
    if cluster_profiles.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(
            "Saved cluster profile features do not match the configured features. "
            "Run training again."
        )

    scaled_features = scaler.transform(dataframe[FEATURE_COLUMNS])
    matches = match_transactions(scaled_features, cluster_profiles)
    logistic_probabilities = logistic_regression.predict_proba(scaled_features)[:, 1]
    logistic_predictions = logistic_regression.predict(scaled_features)
    random_forest_probabilities = random_forest.predict_proba(scaled_features)[:, 1]
    random_forest_predictions = random_forest.predict(scaled_features)
    matches["Logistic_Regression_Fraud_Probability"] = logistic_probabilities
    matches["Logistic_Regression_Prediction"] = np.where(
        logistic_predictions == 1,
        "Fraud",
        "Normal",
    )
    matches["Random_Forest_Fraud_Probability"] = random_forest_probabilities
    matches["Random_Forest_Prediction"] = np.where(
        random_forest_predictions == 1,
        "Fraud",
        "Normal",
    )
    predictions = pd.concat(
        [dataframe.reset_index(drop=True), matches],
        axis=1,
    )
    ensure_output_directories(PREDICTIONS_PATH)
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    print("DBSCAN Cluster Matching prediction counts:")
    print(predictions["DBSCAN_Cluster_Prediction"].value_counts().to_string())
    print("\nLogistic Regression prediction counts:")
    print(predictions["Logistic_Regression_Prediction"].value_counts().to_string())
    print("\nRandom Forest prediction counts:")
    print(predictions["Random_Forest_Prediction"].value_counts().to_string())
    print(f"\nSaved predictions to {PREDICTIONS_PATH}")
    save_evaluation_report(predictions)


if __name__ == "__main__":
    predict()
