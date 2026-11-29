"""
Stage 4 monitoring, retraining and holdout prediction for MP156.
Run from the repository root: python -m src.mp156.monitor
"""
import json
import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.base import clone

from src.mp156.clean import clean_data
from src.mp156.data import load_params, load_csv
from src.mp156.evaluate import compute_mae, evaluate_by_group
from src.mp156.predict import load_model, predict_batch, generate_holdout_predictions


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def psi(reference, current, bins=10):
    """PSI using reference quantile cut points; epsilon avoids log(0)."""
    reference = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    current = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(reference, bins=edges)[0].astype(float)
    cur_counts = np.histogram(current, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def main():
    params = load_params()
    train_path = params["data"]["train_path"]
    later_path = params["data"]["later_path"]
    holdout_path = params["data"]["holdout_path"]
    target = params["data"]["target_column"]
    num_cols = params["data"]["numeric_features"]
    cat_cols = params["data"]["categorical_features"]
    features = num_cols + cat_cols
    model_path = params["model"]["artifact_path"]
    experiment = params["model"]["mlflow_experiment_name"]
    registered_name = params["model"]["registered_model_name"]
    promotion_threshold = float(params["monitoring"]["promotion_mae_improvement"])

    raw_train = load_csv(train_path)
    raw_later = load_csv(later_path)
    clean_train = clean_data(raw_train, is_train=True)
    clean_later = clean_data(raw_later, is_train=False)

    # PSI: cleaned train versus cleaned later period
    psi_values = {col: round(psi(clean_train[col], clean_later[col],
                                  int(params["monitoring"]["psi_bins"])), 6)
                  for col in num_cols}
    most_drifted = max(psi_values, key=psi_values.get)

    # v1 evaluation on all later-period data and by depot
    v1 = load_model(model_path)
    later_preds = predict_batch(v1, clean_later)
    group_mae = evaluate_by_group(clean_later, clean_later[target], later_preds)

    # Date-ordered 70/30 split of later.csv
    later_sorted = clean_later.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * float(params["monitoring"]["retrain_split_ratio"]))
    retrain_part = later_sorted.iloc[:split_idx].copy()
    check_part = later_sorted.iloc[split_idx:].copy()
    if retrain_part.empty or check_part.empty:
        raise ValueError("later.csv does not have enough rows for 70/30 split")

    # v2: same preprocessing + same estimator family as v1, fit on cleaned train + later 70%
    combined = pd.concat([clean_train, retrain_part], ignore_index=True)
    v2 = clone(v1)
    v2.fit(combined[features], combined[target])

    v1_check_pred = predict_batch(v1, check_part)
    v2_check_pred = predict_batch(v2, check_part)
    mae_v1 = compute_mae(check_part[target], v1_check_pred)
    mae_v2 = compute_mae(check_part[target], v2_check_pred)
    promote = mae_v2 <= mae_v1 * (1.0 - promotion_threshold)
    decision = "promote" if promote else "keep"

    # Log v2 as a separate run and register a new model version
    mlflow.set_tracking_uri(params["model"]["mlflow_tracking_uri"])
    mlflow.set_experiment(experiment)
    data_hash = sha256(train_path)
    with mlflow.start_run(run_name="retrain_v2_later_70pct") as run:
        mlflow.log_param("data_sha256", data_hash)
        mlflow.log_param("training_rows", len(combined))
        mlflow.log_param("later_retrain_rows", len(retrain_part))
        mlflow.log_param("check_rows", len(check_part))
        mlflow.log_param("estimator", type(v1.named_steps["reg"]).__name__)
        mlflow.log_metric("mae_v1_check", mae_v1)
        mlflow.log_metric("mae_v2_check", mae_v2)
        mlflow.log_metric("promotion_threshold_improvement", promotion_threshold)
        mlflow.log_param("decision", decision)
        mlflow.sklearn.log_model(v2, artifact_path="model",
                                 serialization_format="cloudpickle")
        run_id = run.info.run_id

    model_uri = f"runs:/{run_id}/model"
    registered = mlflow.register_model(model_uri, registered_name)
    client = MlflowClient()
    if promote:
        client.set_registered_model_alias(registered_name, "champion", registered.version)
        joblib.dump(v2, model_path)
        champion = v2
    else:
        # Preserve v1 as champion; reassert alias to configured v1 version if present.
        champion = v1

    # Exact output schema required by assignment
    holdout = load_csv(holdout_path)
    holdout_clean = clean_data(holdout, is_train=False)
    holdout_preds = predict_batch(champion, holdout_clean)
    out = pd.DataFrame({
        "record_id": holdout_clean["record_id"],
        "prediction": holdout_preds,
    })
    out_path = Path(params["predictions"]["holdout_output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    result = {
        "psi": psi_values,
        "most_drifted_feature": most_drifted,
        "mae_by_group": group_mae,
        "worst_served_group": max(group_mae, key=group_mae.get),
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "decision": decision,
        "v2_run_id": run_id,
        "v2_registered_version": str(registered.version),
        "holdout_rows": len(out),
        "holdout_columns": list(out.columns),
        "holdout_path": str(out_path),
    }
    print(json.dumps(result, indent=2))
    print("\nCopy the reported monitoring values into reports/findings.yaml.")


if __name__ == "__main__":
    main()
