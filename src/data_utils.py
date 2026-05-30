"""Shared data loading and validation helpers."""

from pathlib import Path

import pandas as pd


def load_csv(path: Path, required_columns: list[str]) -> pd.DataFrame:
    """Load a CSV file and verify that model inputs are present and numeric."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required CSV file not found: {path}\n"
            "See README.md for dataset setup instructions."
        )

    dataframe = pd.read_csv(path)
    missing_columns = sorted(set(required_columns) - set(dataframe.columns))
    if missing_columns:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(missing_columns)}"
        )
    if dataframe.empty:
        raise ValueError(f"{path} contains no transactions.")

    non_numeric_columns = [
        column
        for column in required_columns
        if not pd.api.types.is_numeric_dtype(dataframe[column])
    ]
    if non_numeric_columns:
        raise ValueError(
            f"{path} has non-numeric model columns: {', '.join(non_numeric_columns)}"
        )
    if dataframe[required_columns].isnull().any().any():
        raise ValueError(f"{path} contains missing values in required columns.")

    return dataframe


def ensure_output_directories(*paths: Path) -> None:
    """Create parent directories for output files."""
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
