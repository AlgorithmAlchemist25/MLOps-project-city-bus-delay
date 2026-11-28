"""
Unit tests for model evaluation and prediction utilities (Stage 3).
Uses a small in-memory sklearn Pipeline so no trained model file or CSV is needed.
"""

import joblib
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.mp156.evaluate import compute_mae, evaluate_by_group
from src.mp156.predict import (
    FEATURE_COLUMNS,
    generate_holdout_predictions,
    load_model,
    predict_batch,
    predict_single,
)


def _build_dummy_pipeline() -> Pipeline:
    df = pd.DataFrame(
        {
            "route_km": [5.0, 10.0, 15.0, 20.0, 25.0, 12.0],
            "stops": [10, 15, 20, 25, 30, 18],
            "passengers": [20, 40, 50, 70, 80, 35],
            "hour": [8, 10, 14, 17, 20, 12],
            "temp_c": [20.0, 25.0, 30.0, 35.0, 40.0, 28.0],
            "driver_exp_yr": [2.0, 5.0, 10.0, 15.0, 20.0, 8.0],
            "weather": ["clear", "rain", "fog", "clear", "rain", "fog"],
            "depot_zone": ["North", "South", "East", "North", "South", "East"],
            "delay_min": [8.0, 14.0, 22.0, 25.0, 32.0, 18.0],
        }
    )
    num_cols = ["route_km", "stops", "passengers", "hour", "temp_c", "driver_exp_yr"]
    cat_cols = ["weather", "depot_zone"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", preprocessor), ("reg", LinearRegression())])
    pipe.fit(df[FEATURE_COLUMNS], df["delay_min"])
    return pipe


def test_compute_mae():
    assert compute_mae([10.0, 20.0], [12.0, 18.0]) == 2.0


def test_evaluate_by_group():
    df = pd.DataFrame({"depot_zone": ["North", "North", "East"]})
    scores = evaluate_by_group(df, [10.0, 12.0, 20.0], [11.0, 13.0, 25.0])
    assert scores["North"] == 1.0
    assert scores["East"] == 5.0


def test_predict_single_and_batch():
    model = _build_dummy_pipeline()
    sample = {
        "route_km": 12.0,
        "stops": 18,
        "passengers": 45,
        "hour": 14,
        "temp_c": 30.0,
        "driver_exp_yr": 10.0,
        "weather": "clear",
        "depot_zone": "North",
    }
    pred = predict_single(model, sample)
    assert isinstance(pred, float)

    batch_preds = predict_batch(model, pd.DataFrame([sample, sample]))
    assert len(batch_preds) == 2


def test_load_model_roundtrip_and_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError):
        load_model(str(missing_path))

    model = _build_dummy_pipeline()
    saved_path = tmp_path / "model.joblib"
    joblib.dump(model, saved_path)
    loaded = load_model(str(saved_path))
    assert hasattr(loaded, "predict")


def test_generate_holdout_predictions(tmp_path):
    model = _build_dummy_pipeline()
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    holdout_df = pd.DataFrame(
        {
            "record_id": ["R50001", "R50002"],
            "date": ["2026-09-01", "2026-09-01"],
            "route_km": [15.9, 25.7],
            "stops": [31, 23],
            "passengers": [60, 119],
            "hour": [14, 15],
            "temp_c": [11.3, 34.3],
            "driver_exp_yr": [17, 7],
            "weather": ["clear", "rain"],
            "depot_zone": ["North", "East"],
        }
    )
    holdout_csv = tmp_path / "holdout.csv"
    out_csv = tmp_path / "holdout_predictions.csv"
    holdout_df.to_csv(holdout_csv, index=False)

    result = generate_holdout_predictions(
        model_path=str(model_path),
        holdout_path=str(holdout_csv),
        output_path=str(out_csv),
    )
    assert out_csv.exists()
    assert list(result.columns) == ["record_id", "prediction"]
    assert len(result) == 2
