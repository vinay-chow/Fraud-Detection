"""Smoke tests for training and prediction."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import predict, train
from src.config import FEATURE_COLUMNS


class PipelineTest(unittest.TestCase):
    def test_training_sample_retains_fraud_rows(self) -> None:
        dataframe = pd.DataFrame(
            [self._row(float(index), 0) for index in range(10)]
            + [self._row(100.0 + index, 1) for index in range(2)]
        )
        with patch.object(train, "TRAINING_SAMPLE_SIZE", 5):
            sample = train.select_training_sample(dataframe)

        self.assertEqual(len(sample), 5)
        self.assertEqual(int(sample["Class"].sum()), 2)

    def test_training_and_prediction_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            historical_path = root / "data" / "raw" / "creditcard.csv"
            new_path = root / "data" / "raw" / "new_transactions.csv"
            labels_path = root / "data" / "raw" / "new_transaction_labels.csv"
            clustered_path = root / "data" / "processed" / "clustered.csv"
            predictions_path = root / "data" / "processed" / "predictions.csv"
            evaluation_report_path = root / "data" / "processed" / "evaluation.txt"
            scaler_path = root / "models" / "scaler.pkl"
            logistic_regression_path = root / "models" / "logistic_regression.pkl"
            random_forest_path = root / "models" / "random_forest.pkl"
            profiles_path = root / "models" / "profiles.pkl"
            historical_path.parent.mkdir(parents=True)

            normal_rows = [self._row(0.0, 0) for _ in range(6)]
            fraud_rows = [self._row(10.0, 1) for _ in range(6)]
            pd.DataFrame(normal_rows + fraud_rows).to_csv(historical_path, index=False)
            shared_paths = (
                patch.object(train, "HISTORICAL_DATA_PATH", historical_path),
                patch.object(train, "CLUSTERED_DATA_PATH", clustered_path),
                patch.object(train, "NEW_TRANSACTIONS_PATH", new_path),
                patch.object(train, "NEW_TRANSACTION_LABELS_PATH", labels_path),
                patch.object(train, "SCALER_PATH", scaler_path),
                patch.object(train, "LOGISTIC_REGRESSION_PATH", logistic_regression_path),
                patch.object(train, "RANDOM_FOREST_PATH", random_forest_path),
                patch.object(train, "CLUSTER_PROFILES_PATH", profiles_path),
                patch.object(train, "FRAUD_CLUSTER_MIN_COUNT", 3),
                patch.object(predict, "NEW_TRANSACTIONS_PATH", new_path),
                patch.object(predict, "NEW_TRANSACTION_LABELS_PATH", labels_path),
                patch.object(predict, "PREDICTIONS_PATH", predictions_path),
                patch.object(predict, "EVALUATION_REPORT_PATH", evaluation_report_path),
                patch.object(predict, "SCALER_PATH", scaler_path),
                patch.object(predict, "LOGISTIC_REGRESSION_PATH", logistic_regression_path),
                patch.object(predict, "RANDOM_FOREST_PATH", random_forest_path),
                patch.object(predict, "CLUSTER_PROFILES_PATH", profiles_path),
            )
            for patched_value in shared_paths:
                patched_value.start()
            self.addCleanup(lambda: [patched_value.stop() for patched_value in shared_paths])

            train.train()
            predict.predict()

            predictions = pd.read_csv(predictions_path)
            self.assertEqual(len(predictions), 3)
            self.assertTrue(clustered_path.exists())
            self.assertIn("Confusion matrix:", evaluation_report_path.read_text())
            self.assertIn("DBSCAN Cluster Matching", evaluation_report_path.read_text())
            self.assertTrue(labels_path.exists())
            self.assertTrue(scaler_path.exists())
            self.assertIn("DBSCAN_Cluster_Prediction", predictions.columns)
            self.assertIn("Logistic_Regression_Prediction", predictions.columns)
            self.assertIn("Random_Forest_Prediction", predictions.columns)
            self.assertTrue(logistic_regression_path.exists())
            self.assertTrue(random_forest_path.exists())
            self.assertTrue(profiles_path.exists())

    @staticmethod
    def _row(value: float, label: int, include_class: bool = True) -> dict[str, float]:
        row = {"Time": 0.0, **{column: value for column in FEATURE_COLUMNS}}
        if include_class:
            row["Class"] = label
        return row


if __name__ == "__main__":
    unittest.main()
