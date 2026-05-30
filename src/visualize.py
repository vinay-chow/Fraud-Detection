"""Create Matplotlib charts for the three-model prediction comparison."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (
    EVALUATION_GRAPH_PATH,
    NEW_TRANSACTION_LABELS_PATH,
    PREDICTIONS_PATH,
)
from src.data_utils import ensure_output_directories, load_csv

MODEL_COLUMNS = {
    "DBSCAN": "DBSCAN_Cluster_Prediction",
    "Logistic Regression": "Logistic_Regression_Prediction",
    "Random Forest": "Random_Forest_Prediction",
}


def load_evaluation_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Load saved predictions and their held-out labels."""
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {PREDICTIONS_PATH}\n"
            "Run `python -m src.predict` first."
        )
    predictions = pd.read_csv(PREDICTIONS_PATH)
    required_columns = list(MODEL_COLUMNS.values())
    missing_columns = sorted(set(required_columns) - set(predictions.columns))
    if missing_columns:
        raise ValueError(
            f"{PREDICTIONS_PATH} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )
    labels = load_csv(NEW_TRANSACTION_LABELS_PATH, ["Class"])
    if len(predictions) != len(labels):
        raise ValueError(
            f"{PREDICTIONS_PATH} has {len(predictions)} rows, but "
            f"{NEW_TRANSACTION_LABELS_PATH} has {len(labels)} rows."
        )
    return predictions, labels["Class"].to_numpy()


def calculate_metrics(
    predictions: pd.DataFrame,
    actual_classes: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Calculate chart metrics and confusion matrices for every model."""
    rows = []
    matrices = {}
    for model_name, column in MODEL_COLUMNS.items():
        predicted_classes = predictions[column].map({"Normal": 0, "Fraud": 1})
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual_classes,
            predicted_classes,
            labels=[1],
            average=None,
            zero_division=0,
        )
        rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(actual_classes, predicted_classes),
                "Fraud Precision": precision[0],
                "Fraud Recall": recall[0],
                "Fraud F1": f1[0],
            }
        )
        matrices[model_name] = confusion_matrix(actual_classes, predicted_classes)
    return pd.DataFrame(rows), matrices


def create_graph(
    metrics: pd.DataFrame,
    matrices: dict[str, np.ndarray],
) -> None:
    """Render metric bars and confusion matrices to a PNG file."""
    figure = plt.figure(figsize=(16, 10), layout="constrained")
    grid = figure.add_gridspec(2, 3)
    metrics_axis = figure.add_subplot(grid[0, :])

    x_positions = np.arange(len(metrics))
    bar_width = 0.2
    metric_columns = ["Accuracy", "Fraud Precision", "Fraud Recall", "Fraud F1"]
    colors = ["#4472C4", "#70AD47", "#ED7D31", "#A64D79"]
    for index, (column, color) in enumerate(zip(metric_columns, colors)):
        bars = metrics_axis.bar(
            x_positions + (index - 1.5) * bar_width,
            metrics[column],
            width=bar_width,
            label=column,
            color=color,
        )
        metrics_axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)

    metrics_axis.set_title("Fraud Detection Model Comparison", fontsize=15)
    metrics_axis.set_ylabel("Score")
    metrics_axis.set_ylim(0, 1.12)
    metrics_axis.set_xticks(x_positions, metrics["Model"])
    metrics_axis.legend(loc="upper left", ncols=4)
    metrics_axis.grid(axis="y", alpha=0.25)

    for index, (model_name, matrix) in enumerate(matrices.items()):
        axis = figure.add_subplot(grid[1, index])
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(f"{model_name}\nConfusion Matrix")
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_xticks([0, 1], ["Normal", "Fraud"])
        axis.set_yticks([0, 1], ["Normal", "Fraud"])
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    matrix[row, column],
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > matrix.max() / 2 else "black",
                    fontsize=13,
                )
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    ensure_output_directories(EVALUATION_GRAPH_PATH)
    figure.savefig(EVALUATION_GRAPH_PATH, dpi=180)
    plt.close(figure)


def visualize() -> None:
    """Create the graph from saved post-prediction files."""
    predictions, actual_classes = load_evaluation_data()
    metrics, matrices = calculate_metrics(predictions, actual_classes)
    create_graph(metrics, matrices)
    print(metrics.to_string(index=False))
    print(f"\nSaved comparison graph to {EVALUATION_GRAPH_PATH}")


if __name__ == "__main__":
    visualize()
