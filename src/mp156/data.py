"""
Data loading and validation utilities for MP156 (City Bus Delay - Jaipur).
"""

import hashlib
from pathlib import Path
import pandas as pd
import yaml


def load_params(params_path: str = "params.yaml") -> dict:
    """Load project configuration from params.yaml."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_csv(file_path: str) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    return pd.read_csv(path)


def validate_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Check that all required columns exist in the DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def get_data_sha256(file_path: str) -> str:
    """Compute the SHA-256 hash of a file (used for MLflow tracking)."""
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
