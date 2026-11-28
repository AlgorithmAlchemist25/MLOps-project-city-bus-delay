"""
Unit tests for data loading, validation, and cleaning (Stage 2).
Uses small in-memory DataFrames so tests work in CI without CSV files.
"""

import pandas as pd
import pytest

from src.mp156.clean import (
    clean_data,
    fix_unit_mixup,
    remove_duplicates,
    remove_stuck_sensor_rows,
    replace_sentinel_values,
)
from src.mp156.data import validate_columns


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": ["R1", "R1", "R2", "R3", "R4"],
            "date": ["2026-01-05", "2026-01-05", "2026-01-10", "2026-03-01", "2026-04-01"],
            "route_km": [10.0, 10.0, 15.0, 12.0, 20.0],
            "stops": [15, 15, 999, 20, 25],
            "passengers": [40, 40, 50, 60, 45],
            "hour": [9, 9, 11, 15, 18],
            "temp_c": [22.0, 22.0, 25.0, 28.0, 32.0],
            "driver_exp_yr": [120.0, 120.0, 10.0, 144.0, 8.0],
            "weather": [" clear ", " clear ", "rain", "fog", "clear"],
            "depot_zone": ["East", "East", "North", "East", "South"],
            "delay_min": [15.0, 15.0, 20.0, 22.0, 18.0],
        }
    )


def test_remove_duplicates():
    df = _sample_df()
    deduped = remove_duplicates(df)
    assert len(deduped) == 4


def test_fix_unit_mixup_east_months_to_years():
    df = _sample_df()
    fixed = fix_unit_mixup(df)
    # East rows (120, 144) should become 10.0 and 12.0; North (10.0) stays 10.0
    assert fixed.loc[fixed["record_id"] == "R1", "driver_exp_yr"].iloc[0] == 10.0
    assert fixed.loc[fixed["record_id"] == "R2", "driver_exp_yr"].iloc[0] == 10.0


def test_replace_sentinel_stops():
    df = _sample_df()
    replaced = replace_sentinel_values(df)
    assert (replaced["stops"] == 999).sum() == 0
    assert replaced["stops"].isnull().sum() == 1


def test_remove_stuck_sensor_rows():
    df = _sample_df()
    cleaned = remove_stuck_sensor_rows(df)
    assert "R3" not in cleaned["record_id"].values


def test_full_clean_data_pipeline():
    df = _sample_df()
    cleaned = clean_data(df, is_train=True)
    # R1 duplicate removed, R3 stuck sensor removed -> 3 rows left
    assert len(cleaned) == 3
    assert cleaned.isnull().sum().sum() == 0
    assert (cleaned["stops"] == 999).sum() == 0
    assert cleaned.loc[cleaned["record_id"] == "R1", "weather"].iloc[0] == "clear"


def test_validate_columns_raises_on_missing():
    df = pd.DataFrame({"route_km": [10.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_columns(df, ["route_km", "stops"])
