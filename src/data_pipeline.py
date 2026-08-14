"""
data_pipeline.py
================
Handles all data ingestion, validation, cleaning, and preprocessing
for the Signal Pass/Fail Classification Capstone Project.

Dataset: signal-data.csv
  - 1,567 records | 592 columns
  - Time column  : timestamps
  - Feature cols : '0' … '589'  (signal measurements)
  - Target col   : 'Pass/Fail'  (1 = Pass, -1 = Fail)
  - Imbalance    : ~104 Pass vs ~1,463 Fail
  - Contains missing values
"""

import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

# ── paths ───────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DEFAULT_DATA_PATH = ROOT_DIR / "signal-data.csv"   # drop CSV here
ALT_DATA_PATH     = DATA_DIR / "signal-data.csv"   # or here

TARGET_COL = "Pass/Fail"
TIME_COL   = "Time"


# ── 1. INGESTION ────────────────────────────────────────────────────────────

def find_dataset() -> Path:
    """Return the path to the CSV, checking both default locations."""
    for p in [DEFAULT_DATA_PATH, ALT_DATA_PATH]:
        if p.exists():
            return p
    return None


def load_raw_data(filepath: str | Path = None) -> pd.DataFrame:
    """
    Load the raw CSV into a DataFrame.

    Parameters
    ----------
    filepath : str | Path | None
        Explicit path to the CSV file.
        If None the function searches the default locations.

    Returns
    -------
    pd.DataFrame  (raw, unprocessed)
    """
    if filepath is None:
        filepath = find_dataset()
    if filepath is None:
        raise FileNotFoundError(
            "signal-data.csv not found. "
            "Please place it in the project root or in the data/ folder."
        )
    filepath = Path(filepath)
    df = pd.read_csv(filepath, low_memory=False)
    return df


# ── 2. VALIDATION ───────────────────────────────────────────────────────────

def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate that required columns exist and the dataset meets basic criteria.

    Returns
    -------
    dict  with keys: valid (bool), messages (list[str])
    """
    messages = []
    valid = True

    # Check target column
    if TARGET_COL not in df.columns:
        messages.append(f"ERROR: Target column '{TARGET_COL}' not found.")
        valid = False
    else:
        messages.append(f"OK  : Target column '{TARGET_COL}' present.")

    # Check time column
    if TIME_COL not in df.columns:
        messages.append(f"WARNING: Time column '{TIME_COL}' not found – time features will be skipped.")
    else:
        messages.append(f"OK  : Time column '{TIME_COL}' present.")

    # Check size
    if len(df) < 10:
        messages.append("ERROR: Dataset has fewer than 10 rows.")
        valid = False
    else:
        messages.append(f"OK  : {len(df):,} rows loaded.")

    # Check feature columns
    feature_candidates = [c for c in df.columns if c not in [TARGET_COL, TIME_COL]]
    if len(feature_candidates) == 0:
        messages.append("ERROR: No feature columns detected.")
        valid = False
    else:
        messages.append(f"OK  : {len(feature_candidates)} potential feature columns detected.")

    # Check target values
    if TARGET_COL in df.columns:
        unique_vals = df[TARGET_COL].dropna().unique()
        expected = {1, -1, "1", "-1", 1.0, -1.0}
        found = set(unique_vals)
        if found.issubset(expected):
            messages.append(f"OK  : Target values are valid: {sorted([str(v) for v in unique_vals])}.")
        else:
            messages.append(f"WARNING: Unexpected target values found: {unique_vals}. Expected 1 / -1.")

    return {"valid": valid, "messages": messages}


# ── 3. BASIC STATISTICS ─────────────────────────────────────────────────────

def get_dataset_statistics(df: pd.DataFrame) -> dict:
    """
    Compute and return a comprehensive statistics dictionary.
    """
    stats = {}
    stats["n_rows"]    = len(df)
    stats["n_cols"]    = len(df.columns)
    stats["n_missing"] = int(df.isnull().sum().sum())
    stats["missing_pct"] = round(stats["n_missing"] / (stats["n_rows"] * stats["n_cols"]) * 100, 2)
    stats["n_duplicates"] = int(df.duplicated().sum())

    # Per-column missing
    missing_per_col = df.isnull().sum()
    stats["cols_with_missing"] = int((missing_per_col > 0).sum())
    stats["missing_per_col"]   = missing_per_col[missing_per_col > 0].sort_values(ascending=False)

    # Target distribution
    if TARGET_COL in df.columns:
        target = df[TARGET_COL].astype(str)
        vc = target.value_counts()
        stats["class_counts"] = vc.to_dict()
        # normalise label display
        pass_count = int(vc.get("1", vc.get("1.0", 0)))
        fail_count = int(vc.get("-1", vc.get("-1.0", 0)))
        stats["pass_count"] = pass_count
        stats["fail_count"] = fail_count
        total = pass_count + fail_count
        stats["imbalance_ratio"] = round(fail_count / pass_count, 2) if pass_count > 0 else None

    # Data types
    stats["dtypes"] = df.dtypes.astype(str).to_dict()
    stats["numeric_cols"]  = list(df.select_dtypes(include=[np.number]).columns)
    stats["object_cols"]   = list(df.select_dtypes(include=["object"]).columns)

    return stats


# ── 4. CLEANING ──────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame, verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    """
    Full cleaning pipeline:
      1. Coerce target to int {1, -1}
      2. Remove duplicate rows
      3. Replace infinite values with NaN
      4. Drop columns that are >95 % missing
      5. Impute remaining missing values (median for numeric, mode for object)
      6. Drop constant features (zero variance)

    Returns
    -------
    (cleaned_df, report_dict)
    """
    report = {}
    df = df.copy()

    # ── Step 1: coerce target ──────────────────────────────────────────────
    if TARGET_COL in df.columns:
        df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
        before_target = len(df)
        df = df[df[TARGET_COL].isin([1, -1, 1.0, -1.0])].copy()
        df[TARGET_COL] = df[TARGET_COL].astype(int)
        report["rows_dropped_invalid_target"] = before_target - len(df)

    # ── Step 2: remove duplicates ──────────────────────────────────────────
    n_before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = n_before - len(df)

    # ── Step 3: replace inf ────────────────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    inf_count = np.isinf(df[numeric_cols].values).sum()
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    report["inf_values_replaced"] = int(inf_count)

    # ── Step 4: drop high-missing columns (>95 %) ─────────────────────────
    miss_ratio = df.isnull().mean()
    high_miss_cols = miss_ratio[miss_ratio > 0.95].index.tolist()
    # Never drop target or time
    high_miss_cols = [c for c in high_miss_cols if c not in [TARGET_COL, TIME_COL]]
    df = df.drop(columns=high_miss_cols)
    report["cols_dropped_high_missing"] = len(high_miss_cols)

    # ── Step 5: impute remaining NaN ──────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != TARGET_COL]
    obj_cols     = df.select_dtypes(include=["object"]).columns.tolist()
    obj_cols     = [c for c in obj_cols if c != TIME_COL]

    n_imputed = 0
    for col in numeric_cols:
        n_nan = df[col].isnull().sum()
        if n_nan > 0:
            df[col] = df[col].fillna(df[col].median())
            n_imputed += n_nan
    for col in obj_cols:
        n_nan = df[col].isnull().sum()
        if n_nan > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
            n_imputed += n_nan
    report["values_imputed"] = int(n_imputed)

    # ── Step 6: drop constant / zero-variance columns ─────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != TARGET_COL]
    constant_cols = [c for c in numeric_cols if df[c].nunique() <= 1]
    df = df.drop(columns=constant_cols)
    report["constant_cols_dropped"] = len(constant_cols)

    report["final_rows"] = len(df)
    report["final_cols"] = len(df.columns)

    return df, report


# ── 5. TIME PROCESSING ───────────────────────────────────────────────────────

def process_time_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Parse the Time column and extract:
      hour, day_of_week, month, day

    Notes on leakage avoidance
    --------------------------
    - 'year' is dropped: if training & test come from the same production run
      the year is a near-constant and provides no generalisation signal.
    - Extracted features are added BEFORE the train/test split, but they carry
      no future-target information (they describe when a sample was collected,
      not whether it passed or failed).

    Returns
    -------
    (df_with_time_features, list_of_new_col_names)
    """
    new_cols = []
    if TIME_COL not in df.columns:
        return df, new_cols

    df = df.copy()
    try:
        dt = pd.to_datetime(df[TIME_COL], infer_datetime_format=True, errors="coerce")
        valid_mask = dt.notna()

        if valid_mask.sum() > 0:
            df["time_hour"]        = dt.dt.hour.astype(float)
            df["time_day_of_week"] = dt.dt.dayofweek.astype(float)
            df["time_month"]       = dt.dt.month.astype(float)
            df["time_day"]         = dt.dt.day.astype(float)
            new_cols = ["time_hour", "time_day_of_week", "time_month", "time_day"]

            # Fill NaN in time cols for rows where parse failed
            for c in new_cols:
                df[c] = df[c].fillna(df[c].median())
    except Exception:
        pass  # time column unparseable – skip without crashing

    # Drop raw Time column (not a numerical feature)
    df = df.drop(columns=[TIME_COL], errors="ignore")
    return df, new_cols


# ── 6. FEATURE / TARGET SPLIT ────────────────────────────────────────────────

def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate features (X) from target (y).

    Returns
    -------
    (X: pd.DataFrame, y: pd.Series)
    """
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' missing from DataFrame.")

    y = df[TARGET_COL].copy()
    X = df.drop(columns=[TARGET_COL])
    return X, y


# ── 7. FULL PIPELINE (convenience wrapper) ──────────────────────────────────

def run_full_pipeline(filepath: str | Path = None) -> dict:
    """
    Run the complete data pipeline end-to-end.

    Returns
    -------
    dict with keys:
        raw_df        – original DataFrame
        cleaned_df    – after cleaning (still has target & time features)
        X             – feature matrix (pd.DataFrame)
        y             – target vector  (pd.Series)
        stats         – dataset statistics
        clean_report  – cleaning summary
        time_cols     – list of extracted time feature names
        validation    – validation report
    """
    # Ingest
    raw_df = load_raw_data(filepath)

    # Validate
    validation = validate_dataset(raw_df)

    # Stats on raw
    stats = get_dataset_statistics(raw_df)

    # Clean
    cleaned_df, clean_report = clean_data(raw_df)

    # Time features
    cleaned_df, time_cols = process_time_features(cleaned_df)

    # Split
    X, y = split_features_target(cleaned_df)

    return {
        "raw_df"      : raw_df,
        "cleaned_df"  : cleaned_df,
        "X"           : X,
        "y"           : y,
        "stats"       : stats,
        "clean_report": clean_report,
        "time_cols"   : time_cols,
        "validation"  : validation,
    }


# ── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = run_full_pipeline()
    print("\n=== VALIDATION ===")
    for m in result["validation"]["messages"]:
        print(" ", m)

    print("\n=== STATS ===")
    s = result["stats"]
    print(f"  Rows         : {s['n_rows']:,}")
    print(f"  Columns      : {s['n_cols']:,}")
    print(f"  Missing vals : {s['n_missing']:,}  ({s['missing_pct']}%)")
    print(f"  Duplicates   : {s['n_duplicates']:,}")
    print(f"  Pass count   : {s.get('pass_count', 'N/A')}")
    print(f"  Fail count   : {s.get('fail_count', 'N/A')}")
    print(f"  Imbal. ratio : {s.get('imbalance_ratio', 'N/A')}")

    print("\n=== CLEAN REPORT ===")
    for k, v in result["clean_report"].items():
        print(f"  {k:<35}: {v}")

    print("\n=== FINAL X SHAPE ===")
    print(f"  {result['X'].shape}")
    print(f"  Time cols added: {result['time_cols']}")
