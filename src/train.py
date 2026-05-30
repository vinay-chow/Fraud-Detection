"""Train DBSCAN and save reusable historical cluster profiles."""

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLUSTER_PROFILES_PATH,
    CLUSTERED_DATA_PATH,
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    FEATURE_COLUMNS,
    FRAUD_CLUSTER_MIN_COUNT,
    FRAUD_CLUSTER_MIN_RATE,
    HISTORICAL_DATA_PATH,
    LABEL_COLUMN,
    LOGISTIC_REGRESSION_PATH,
    NEW_TRANSACTION_LABELS_PATH,
    NEW_TRANSACTIONS_PATH,
    RANDOM_FOREST_ESTIMATORS,
    RANDOM_FOREST_PATH,
    SAMPLE_RANDOM_STATE,
    SCALER_PATH,
    TEST_SIZE,
    TRAINING_SAMPLE_SIZE,
)
from src.data_utils import ensure_output_directories, load_csv


def build_cluster_profiles(
    scaled_features: np.ndarray,
    labels: np.ndarray,
    classes: np.ndarray,
) -> dict[str, Any]:
    """Build matching profiles for all non-noise DBSCAN clusters."""
    profiles = []
    for cluster_id in sorted(set(labels) - {-1}):
        member_mask = labels == cluster_id
        members = scaled_features[member_mask]
        member_classes = classes[member_mask]
        centroid = members.mean(axis=0)
        distances = np.linalg.norm(members - centroid, axis=1)
        fraud_count = int(member_classes.sum())
        total_count = int(member_mask.sum())
        fraud_rate = fraud_count / total_count
        profiles.append(
            {
                "cluster_id": int(cluster_id),
                "centroid": centroid,
                "radius": float(distances.max()),
                "total_transactions": total_count,
                "fraud_transactions": fraud_count,
                "fraud_rate": fraud_rate,
                "is_fraud_dominant": (
                    fraud_count >= FRAUD_CLUSTER_MIN_COUNT
                    and fraud_rate >= FRAUD_CLUSTER_MIN_RATE
                ),
            }
        )

    return {
        "feature_columns": FEATURE_COLUMNS,
        "profiles": profiles,
    }


def summarize_clusters(labels: np.ndarray, classes: np.ndarray) -> pd.DataFrame:
    """Return a human-readable summary ordered by fraud count and cluster size."""
    summary = pd.DataFrame({"Cluster": labels, LABEL_COLUMN: classes})
    summary = (
        summary.groupby("Cluster", as_index=False)
        .agg(
            total_transactions=(LABEL_COLUMN, "size"),
            fraud_transactions=(LABEL_COLUMN, "sum"),
        )
        .sort_values(
            ["fraud_transactions", "total_transactions"],
            ascending=[False, False],
        )
    )
    summary["fraud_rate"] = (
        summary["fraud_transactions"] / summary["total_transactions"]
    )
    return summary


def select_training_sample(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Keep fraud examples and fill the sample with reproducible normal rows."""
    if len(dataframe) <= TRAINING_SAMPLE_SIZE:
        return dataframe.reset_index(drop=True)

    fraud_rows = dataframe[dataframe[LABEL_COLUMN] == 1]
    normal_rows = dataframe[dataframe[LABEL_COLUMN] == 0]
    if len(fraud_rows) >= TRAINING_SAMPLE_SIZE:
        return fraud_rows.sample(
            n=TRAINING_SAMPLE_SIZE,
            random_state=SAMPLE_RANDOM_STATE,
        ).reset_index(drop=True)

    sampled_normals = normal_rows.sample(
        n=TRAINING_SAMPLE_SIZE - len(fraud_rows),
        random_state=SAMPLE_RANDOM_STATE,
    )
    return (
        pd.concat([fraud_rows, sampled_normals])
        .sample(frac=1, random_state=SAMPLE_RANDOM_STATE)
        .reset_index(drop=True)
    )


def train() -> None:
    """Run the complete training pipeline."""
    dataframe = load_csv(HISTORICAL_DATA_PATH, FEATURE_COLUMNS + [LABEL_COLUMN])
    invalid_classes = sorted(set(dataframe[LABEL_COLUMN].unique()) - {0, 1})
    if invalid_classes:
        raise ValueError(
            f"{HISTORICAL_DATA_PATH} has invalid Class values: {invalid_classes}"
        )
    dataframe = select_training_sample(dataframe)

    scaler = StandardScaler()
    training_dataframe, evaluation_dataframe = train_test_split(
        dataframe,
        test_size=TEST_SIZE,
        random_state=SAMPLE_RANDOM_STATE,
        stratify=dataframe[LABEL_COLUMN],
    )
    training_dataframe = training_dataframe.reset_index(drop=True)
    evaluation_dataframe = evaluation_dataframe.reset_index(drop=True)

    scaled_features = scaler.fit_transform(training_dataframe[FEATURE_COLUMNS])
    classes = training_dataframe[LABEL_COLUMN].to_numpy()
    labels = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(
        scaled_features
    )
    profiles = build_cluster_profiles(
        scaled_features,
        labels,
        classes,
    )
    logistic_regression = LogisticRegression(
        class_weight="balanced",
        max_iter=1_000,
        random_state=SAMPLE_RANDOM_STATE,
    )
    logistic_regression.fit(scaled_features, classes)
    random_forest = RandomForestClassifier(
        n_estimators=RANDOM_FOREST_ESTIMATORS,
        random_state=SAMPLE_RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    random_forest.fit(scaled_features, classes)

    clustered_dataframe = training_dataframe.copy()
    clustered_dataframe["Cluster"] = labels
    ensure_output_directories(
        SCALER_PATH,
        LOGISTIC_REGRESSION_PATH,
        RANDOM_FOREST_PATH,
        CLUSTER_PROFILES_PATH,
        CLUSTERED_DATA_PATH,
        NEW_TRANSACTIONS_PATH,
        NEW_TRANSACTION_LABELS_PATH,
    )
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(logistic_regression, LOGISTIC_REGRESSION_PATH)
    joblib.dump(random_forest, RANDOM_FOREST_PATH)
    joblib.dump(profiles, CLUSTER_PROFILES_PATH)
    clustered_dataframe.to_csv(CLUSTERED_DATA_PATH, index=False)
    evaluation_dataframe.drop(columns=[LABEL_COLUMN]).to_csv(
        NEW_TRANSACTIONS_PATH,
        index=False,
    )
    evaluation_dataframe[[LABEL_COLUMN]].to_csv(
        NEW_TRANSACTION_LABELS_PATH,
        index=False,
    )

    summary = summarize_clusters(labels, classes)
    dominant_clusters = [
        profile["cluster_id"]
        for profile in profiles["profiles"]
        if profile["is_fraud_dominant"]
    ]
    print("Cluster summary:")
    print(summary.to_string(index=False))
    print(
        f"\nSelected sample: {len(dataframe)} rows "
        f"({int(dataframe[LABEL_COLUMN].sum())} fraud, "
        f"{int((dataframe[LABEL_COLUMN] == 0).sum())} normal)"
    )
    print(f"Model training rows: {len(training_dataframe)}")
    print(f"Held-out prediction rows: {len(evaluation_dataframe)}")
    print(f"\nFraud-dominant historical clusters: {dominant_clusters}")
    print(f"\nSaved clustered transactions to {CLUSTERED_DATA_PATH}")
    print(f"Saved held-out transactions to {NEW_TRANSACTIONS_PATH}")
    print(f"Saved held-out labels to {NEW_TRANSACTION_LABELS_PATH}")


if __name__ == "__main__":
    train()
