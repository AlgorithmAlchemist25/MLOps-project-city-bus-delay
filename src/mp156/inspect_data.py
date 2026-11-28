"""
Data inspection script for MP156 (City Bus Delay - Jaipur).

Checks train.csv, later.csv, and holdout_features.csv for the seven
data quality problems described in STUDENT_HANDBOOK.md:
1. leaking_column
2. unit_mixup
3. sentinel_value
4. duplicate_rows
5. stuck_sensor
6. target_typos
7. spelling_variants
"""

import hashlib
from pathlib import Path
import pandas as pd
import yaml


def load_params(params_path: str = "params.yaml") -> dict:
    """Load project configuration from params.yaml."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: str) -> str:
    """Return the SHA-256 hex digest of a file."""
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def inspect_all() -> None:
    params = load_params()
    train_path = params["data"]["train_path"]
    later_path = params["data"]["later_path"]
    holdout_path = params["data"]["holdout_path"]
    target = params["data"]["target_column"]
    num_cols = params["data"]["numeric_features"]
    cat_cols = params["data"]["categorical_features"]

    if not Path(train_path).exists():
        print(f"File not found: {train_path}")
        return

    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)
    holdout_df = pd.read_csv(holdout_path)

    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"train.csv SHA-256 : {compute_sha256(train_path)}")
    print(f"train.csv shape   : {train_df.shape}")
    print(f"later.csv shape   : {later_df.shape}")
    print(f"holdout shape     : {holdout_df.shape}")

    print("\nMissing values in train.csv:")
    print(train_df.isnull().sum())

    # 1. Leaking column check
    print("\n" + "=" * 60)
    print("1. LEAKING COLUMN CHECK (columns in train but not holdout)")
    print("=" * 60)
    train_features = set(train_df.columns) - {target}
    holdout_cols = set(holdout_df.columns)
    extra_in_train = train_features - holdout_cols
    print(f"Columns in train (excluding target) missing from holdout: {extra_in_train}")

    # 2. Unit mixup check (group by depot_zone)
    print("\n" + "=" * 60)
    print("2. UNIT MIXUP CHECK (min / mean / max by depot_zone)")
    print("=" * 60)
    for col in num_cols:
        if col in train_df.columns:
            stats = train_df.groupby("depot_zone")[col].agg(["min", "mean", "max"])
            print(f"\n--- {col} ---")
            print(stats)

    # 3. Sentinel value check
    print("\n" + "=" * 60)
    print("3. SENTINEL VALUE CHECK (top repeated & extreme values)")
    print("=" * 60)
    for col in num_cols:
        if col in train_df.columns:
            top_vals = train_df[col].value_counts(dropna=False).head(5).to_dict()
            print(
                f"{col}: min={train_df[col].min()}, max={train_df[col].max()}, "
                f"top_counts={top_vals}"
            )

    # 4. Duplicate rows check
    print("\n" + "=" * 60)
    print("4. DUPLICATE ROWS CHECK")
    print("=" * 60)
    dup_count = int(train_df.duplicated().sum())
    print(f"Extra duplicate rows in train.csv: {dup_count}")

    # 5. Stuck sensor check (sort by date, look for long consecutive identical values)
    print("\n" + "=" * 60)
    print("5. STUCK SENSOR CHECK (consecutive identical values sorted by date)")
    print("=" * 60)
    sorted_df = train_df.sort_values("date").reset_index(drop=True)
    for col in num_cols:
        if col not in sorted_df.columns:
            continue
        # Group consecutive equal values
        groups = (sorted_df[col] != sorted_df[col].shift()).cumsum()
        run_lengths = sorted_df.groupby(groups).agg(
            value=(col, "first"),
            count=(col, "size"),
            start_date=("date", "first"),
            end_date=("date", "last"),
        )
        longest = run_lengths.sort_values("count", ascending=False).head(3)
        print(f"\n--- {col} (top 3 longest identical runs) ---")
        print(longest.to_string(index=False))

    # 6. Target typos check
    print("\n" + "=" * 60)
    print("6. TARGET TYPOS CHECK (largest delay_min values)")
    print("=" * 60)
    top_targets = train_df[target].dropna().sort_values(ascending=False).head(15).tolist()
    print(f"Top 15 {target} values: {top_targets}")
    print(f"Min {target}: {train_df[target].min()}, Median: {train_df[target].median()}")

    # 7. Spelling variants check
    print("\n" + "=" * 60)
    print("7. SPELLING VARIANTS CHECK (train.csv vs later.csv)")
    print("=" * 60)
    for col in cat_cols:
        if col in train_df.columns:
            print(f"\n--- {col} (train.csv) ---")
            print(train_df[col].value_counts(dropna=False))
            print(f"\n--- {col} (later.csv) ---")
            print(later_df[col].value_counts(dropna=False))


if __name__ == "__main__":
    inspect_all()
