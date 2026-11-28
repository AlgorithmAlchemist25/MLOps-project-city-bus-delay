"""
Data cleaning and preprocessing functions for MP156 (City Bus Delay - Jaipur).

Handles the data quality issues found in train.csv:
1. Duplicate rows (48 extra copies)
2. Unit mixup in driver_exp_yr for depot_zone == 'East' (months -> years, / 12)
3. Sentinel value in stops (999 -> NaN -> median imputation)
4. Stuck sensor in hour (15 from 2026-02-24 to 2026-03-13)
5. Basic text normalization for categorical columns
"""

import numpy as np
import pandas as pd


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    return df.drop_duplicates().copy()


def fix_unit_mixup(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert driver_exp_yr from months to years for East depot if recorded in months.

    We check if East's median driver_exp_yr is > 25 (since normal years are 1-25)
    so we do not accidentally divide already-clean datasets like later.csv.
    """
    df = df.copy()
    if "depot_zone" in df.columns and "driver_exp_yr" in df.columns:
        east_mask = df["depot_zone"].astype(str).str.strip() == "East"
        if east_mask.any() and df.loc[east_mask, "driver_exp_yr"].median() > 25:
            df.loc[east_mask, "driver_exp_yr"] = df.loc[east_mask, "driver_exp_yr"] / 12.0
    return df


def replace_sentinel_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace sentinel value 999 in stops with NaN."""
    df = df.copy()
    if "stops" in df.columns:
        df["stops"] = df["stops"].replace(999, np.nan)
    return df


def remove_stuck_sensor_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows from the stuck-hour sensor window (2026-02-24 to 2026-03-13, hour == 15).
    """
    df = df.copy()
    if "date" in df.columns and "hour" in df.columns:
        stuck_mask = (
            (df["date"] >= "2026-02-24")
            & (df["date"] <= "2026-03-13")
            & (df["hour"] == 15)
        )
        df = df.loc[~stuck_mask].copy()
    return df


def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Clean extra spaces and casing in categorical columns."""
    df = df.copy()
    if "weather" in df.columns:
        df["weather"] = df["weather"].astype(str).str.strip().str.lower()
    if "depot_zone" in df.columns:
        df["depot_zone"] = df["depot_zone"].astype(str).str.strip()
    return df


def fill_missing_numeric(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Fill missing numeric values with each column's median."""
    df = df.copy()
    for col in numeric_cols:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    return df


def clean_data(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Run the full cleaning pipeline on a bus delay DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw input DataFrame.
    is_train : bool
        If True, also removes stuck-sensor rows from the training window.
    """
    numeric_cols = ["route_km", "stops", "passengers", "hour", "temp_c", "driver_exp_yr"]

    df = normalize_categories(df)
    df = remove_duplicates(df)
    df = fix_unit_mixup(df)
    df = replace_sentinel_values(df)
    if is_train:
        df = remove_stuck_sensor_rows(df)
    df = fill_missing_numeric(df, numeric_cols)

    return df.reset_index(drop=True)


def get_features_and_target(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str | None = "delay_min",
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Split a cleaned DataFrame into feature matrix X and optional target y."""
    X = df[feature_columns].copy()
    y = df[target_column].copy() if target_column and target_column in df.columns else None
    return X, y
