"""
Model loading and prediction utilities for MP156 (City Bus Delay - Jaipur).
"""

from pathlib import Path
from typing import Any
import joblib
import pandas as pd

FEATURE_COLUMNS = [
    "route_km",
    "stops",
    "passengers",
    "hour",
    "temp_c",
    "driver_exp_yr",
    "weather",
    "depot_zone",
]


def load_model(model_path: str = "models/model.joblib") -> Any:
    """
    Load the trained scikit-learn Pipeline from disk.

    Raises FileNotFoundError with a helpful message if the model has not been
    downloaded from Google Colab yet.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Run notebooks/colab_training.ipynb in Google Colab and place "
            "the downloaded model.joblib into models/model.joblib."
        )
    return joblib.load(path)


def predict_single(model: Any, features: dict[str, Any]) -> float:
    """Predict delay_min for a single trip dictionary."""
    df = pd.DataFrame([features])[FEATURE_COLUMNS]
    pred = model.predict(df)[0]
    return float(round(pred, 2))


def predict_batch(model: Any, df: pd.DataFrame) -> list[float]:
    """Predict delay_min for a DataFrame of trips."""
    X = df[FEATURE_COLUMNS].copy()
    preds = model.predict(X)
    return [float(round(p, 2)) for p in preds]


def generate_holdout_predictions(
    model_path: str | None = None,
    holdout_path: str | None = None,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Generate predictions for holdout_features.csv and save to CSV.

    Output has exactly two columns: record_id, prediction.
    """
    from src.mp156.clean import clean_data
    from src.mp156.data import load_csv, load_params

    params = load_params()
    model_file = model_path or params["model"]["artifact_path"]
    holdout_file = holdout_path or params["data"]["holdout_path"]
    out_file = Path(output_path or params["predictions"]["holdout_output_path"])

    model = load_model(model_file)
    holdout_df = load_csv(holdout_file)
    cleaned_holdout = clean_data(holdout_df, is_train=False)

    preds = predict_batch(model, cleaned_holdout)
    result = pd.DataFrame(
        {
            "record_id": cleaned_holdout["record_id"],
            "prediction": preds,
        }
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_file, index=False)
    return result


if __name__ == "__main__":
    df_out = generate_holdout_predictions()
    print(f"Saved {len(df_out)} holdout predictions to predictions/holdout_predictions.csv")
    print(df_out.head())
