"""
predictor.py
============
Model persistence (save / load) and prediction engine for the
Signal Pass/Fail Classification Capstone Project.

Responsibilities
----------------
1. Save the complete trained artefact bundle (model + selectors + scaler +
   feature metadata) to a single .joblib file so retraining is never
   required at prediction time.
2. Load an artefact bundle and expose a clean predict() interface.
3. Accept predictions from:
      a) a pd.DataFrame of raw signal rows (uploaded CSV)
      b) a dict of {feature_name: value} (manual entry in the UI)
4. Apply the identical preprocessing / feature-selection pipeline that was
   used during training (no leakage, no refit).
5. Return a structured result dict per row:
      - label       : "PASS" | "FAIL"
      - numeric     : 1 | -1
      - confidence  : probability of the predicted class [0..1]
      - pass_prob   : P(PASS)
      - fail_prob   : P(FAIL)
6. Maintain a prediction history CSV that can be downloaded from the UI.
"""

import json
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent.parent
MODELS_DIR  = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

ARTEFACT_FILE    = MODELS_DIR / "model_bundle.joblib"
HISTORY_CSV_FILE = REPORTS_DIR / "prediction_history.csv"
METADATA_FILE    = MODELS_DIR / "model_metadata.json"

LABEL_MAP = {1: "PASS", -1: "FAIL"}


# ── 1. ARTEFACT BUNDLE ────────────────────────────────────────────────────────

def build_artefact_bundle(
    best_model,
    model_name:     str,
    feature_names:  list,
    scaler,
    selectors:      dict,
    fp_report:      dict,
    train_metrics:  dict,
    smote_report:   dict,
    comparison_df:  pd.DataFrame,
) -> dict:
    """
    Pack everything required for reproducible prediction into one dict.

    Parameters
    ----------
    best_model    : fitted sklearn-compatible estimator
    model_name    : human-readable name
    feature_names : list of feature column names after full feature pipeline
    scaler        : fitted RobustScaler / StandardScaler
    selectors     : dict returned by run_feature_pipeline  (variance + kbest)
    fp_report     : feature pipeline summary dict
    train_metrics : test-set evaluation metrics dict
    smote_report  : SMOTE statistics dict
    comparison_df : pd.DataFrame – all-model comparison table

    Returns
    -------
    bundle dict
    """
    bundle = {
        "model"            : best_model,
        "model_name"       : model_name,
        "feature_names"    : feature_names,
        "scaler"           : scaler,
        "selectors"        : selectors,          # {"variance_threshold": vt, "kbest": kb}
        "fp_report"        : fp_report,
        "train_metrics"    : train_metrics,
        "smote_report"     : smote_report,
        "comparison_df"    : comparison_df,
        "saved_at"         : datetime.now().isoformat(),
        "bundle_version"   : "1.0",
    }
    return bundle


# ── 2. SAVE ───────────────────────────────────────────────────────────────────

def save_artefact(bundle: dict, path: Path = ARTEFACT_FILE) -> Path:
    """
    Serialise the bundle to disk using joblib (handles numpy arrays efficiently).

    Returns
    -------
    Path where the bundle was saved.
    """
    joblib.dump(bundle, path, compress=3)

    # Also write a lightweight JSON metadata sidecar (human-readable)
    meta = {
        "model_name"          : bundle["model_name"],
        "saved_at"            : bundle["saved_at"],
        "bundle_version"      : bundle["bundle_version"],
        "n_features"          : len(bundle["feature_names"]),
        "feature_names_sample": bundle["feature_names"][:10],
        "test_roc_auc"        : bundle["train_metrics"].get("roc_auc"),
        "test_f1_macro"       : bundle["train_metrics"].get("f1_macro"),
        "test_mcc"            : bundle["train_metrics"].get("mcc"),
        "test_accuracy"       : bundle["train_metrics"].get("accuracy"),
        "smote_report"        : bundle.get("smote_report", {}),
    }
    with open(METADATA_FILE, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    return path


# ── 3. LOAD ───────────────────────────────────────────────────────────────────

def load_artefact(path: Path = ARTEFACT_FILE) -> dict:
    """
    Load a previously saved artefact bundle.

    Raises
    ------
    FileNotFoundError if the bundle does not exist.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No trained model found at '{path}'.\n"
            "Please train the model first via the Dashboard → Model Training tab."
        )
    return joblib.load(path)


def artefact_exists(path: Path = ARTEFACT_FILE) -> bool:
    """Return True if a saved bundle is present on disk."""
    return Path(path).exists()


def load_metadata() -> dict | None:
    """Return the JSON metadata sidecar, or None if it doesn't exist."""
    if METADATA_FILE.exists():
        with open(METADATA_FILE) as f:
            return json.load(f)
    return None


# ── 4. RAW → PIPELINE TRANSFORM ──────────────────────────────────────────────

def _apply_pipeline_transform(
    X_raw: pd.DataFrame,
    bundle: dict,
) -> pd.DataFrame:
    """
    Apply the saved feature-pipeline transforms to new raw data.

    Steps (must mirror training pipeline exactly):
      1. Keep / align columns that were present at training time (before feature selection)
      2. Apply VarianceThreshold  (already fitted on training data)
      3. Apply SelectKBest        (already fitted on training data)
      4. Apply Scaler             (already fitted on training data)

    Missing columns are filled with 0.0 (neutral after scaling).
    Extra unknown columns are ignored.
    """
    selectors = bundle["selectors"]
    scaler    = bundle["scaler"]

    X = X_raw.copy()

    # ── Step 1: Align columns to what was known at variance-threshold stage
    vt_sel    = selectors.get("variance_threshold")
    kb_sel    = selectors.get("kbest")

    if vt_sel is not None:
        # The variance threshold was fit on all numeric feature columns
        # We need to know which columns it saw. We recover them from feature_names_in_
        if hasattr(vt_sel, "feature_names_in_"):
            expected_cols = list(vt_sel.feature_names_in_)
        else:
            # fall back – use all columns kept by kbest
            expected_cols = None

        if expected_cols is not None:
            # Add missing cols as 0, drop unknown cols
            for col in expected_cols:
                if col not in X.columns:
                    X[col] = 0.0
            X = X[expected_cols]

        # Apply variance threshold
        try:
            X_arr  = vt_sel.transform(X)
            kept   = X.columns[vt_sel.get_support()].tolist()
            X      = pd.DataFrame(X_arr, columns=kept, index=X.index)
        except Exception:
            pass

    if kb_sel is not None:
        # Apply SelectKBest
        try:
            if hasattr(kb_sel, "feature_names_in_"):
                expected_kb = list(kb_sel.feature_names_in_)
                for col in expected_kb:
                    if col not in X.columns:
                        X[col] = 0.0
                X = X[expected_kb]

            X_arr  = kb_sel.transform(X)
            kept   = X.columns[kb_sel.get_support()].tolist()
            X      = pd.DataFrame(X_arr, columns=kept, index=X.index)
        except Exception:
            pass

    # ── Step 2: Align to final feature list ──────────────────────────────
    final_features = bundle["feature_names"]
    for col in final_features:
        if col not in X.columns:
            X[col] = 0.0
    X = X[final_features]

    # ── Step 3: Scale ─────────────────────────────────────────────────────
    try:
        X_scaled = scaler.transform(X)
        X = pd.DataFrame(X_scaled, columns=final_features, index=X.index)
    except Exception:
        pass

    return X


# ── 5. PREDICT ────────────────────────────────────────────────────────────────

def predict_dataframe(
    df_raw: pd.DataFrame,
    bundle: dict,
    drop_target: bool = True,
) -> pd.DataFrame:
    """
    Run predictions on a DataFrame of raw signal rows.

    Parameters
    ----------
    df_raw     : raw feature data (may include Time and Pass/Fail columns)
    bundle     : loaded artefact bundle
    drop_target: remove Pass/Fail column if present before predicting

    Returns
    -------
    pd.DataFrame with columns:
        row_index, prediction_label, prediction_numeric,
        pass_probability, fail_probability, confidence
    """
    from src.data_pipeline import TIME_COL, TARGET_COL

    X = df_raw.copy()

    # Drop non-feature columns
    cols_to_drop = []
    if drop_target and TARGET_COL in X.columns:
        cols_to_drop.append(TARGET_COL)
    if TIME_COL in X.columns:
        cols_to_drop.append(TIME_COL)
    X = X.drop(columns=cols_to_drop, errors="ignore")

    # Coerce to numeric
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Apply pipeline
    X_proc = _apply_pipeline_transform(X, bundle)

    model    = bundle["model"]
    y_pred   = model.predict(X_proc)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_proc)
        # Determine column order (classes_ may be [-1, 1] or [0, 1])
        classes = list(model.classes_)
        if -1 in classes:
            fail_idx = classes.index(-1)
            pass_idx = classes.index(1)
        else:
            fail_idx = 0
            pass_idx = 1
        fail_prob = proba[:, fail_idx]
        pass_prob = proba[:, pass_idx]
    else:
        pass_prob = (y_pred == 1).astype(float)
        fail_prob = (y_pred == -1).astype(float)

    confidence = np.where(y_pred == 1, pass_prob, fail_prob)

    results = pd.DataFrame({
        "row_index"          : df_raw.index.tolist(),
        "prediction_label"   : [LABEL_MAP.get(p, str(p)) for p in y_pred],
        "prediction_numeric" : y_pred.tolist(),
        "pass_probability"   : np.round(pass_prob, 4).tolist(),
        "fail_probability"   : np.round(fail_prob, 4).tolist(),
        "confidence"         : np.round(confidence, 4).tolist(),
        "predicted_at"       : datetime.now().isoformat(),
    })

    return results


def predict_single(
    feature_dict: dict,
    bundle: dict,
) -> dict:
    """
    Predict for a single record supplied as a feature dict.

    Parameters
    ----------
    feature_dict : {feature_name: value, ...}
                   Can be a partial dict – missing features default to 0.
    bundle       : loaded artefact bundle

    Returns
    -------
    dict with keys: label, numeric, pass_prob, fail_prob, confidence
    """
    df = pd.DataFrame([feature_dict])
    result_df = predict_dataframe(df, bundle, drop_target=False)
    row = result_df.iloc[0]
    return {
        "label"      : row["prediction_label"],
        "numeric"    : int(row["prediction_numeric"]),
        "pass_prob"  : float(row["pass_probability"]),
        "fail_prob"  : float(row["fail_probability"]),
        "confidence" : float(row["confidence"]),
    }


# ── 6. PREDICTION HISTORY ─────────────────────────────────────────────────────

def append_to_history(
    results_df: pd.DataFrame,
    source: str = "upload",
) -> Path:
    """
    Append prediction results to the running history CSV.

    Parameters
    ----------
    results_df : DataFrame returned by predict_dataframe()
    source     : 'upload' | 'manual' – how the data was provided

    Returns
    -------
    Path to the history CSV.
    """
    df = results_df.copy()
    df["source"] = source

    if HISTORY_CSV_FILE.exists():
        existing = pd.read_csv(HISTORY_CSV_FILE)
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df

    combined.to_csv(HISTORY_CSV_FILE, index=False)
    return HISTORY_CSV_FILE


def load_history() -> pd.DataFrame | None:
    """Load prediction history from disk; return None if none exists."""
    if HISTORY_CSV_FILE.exists():
        return pd.read_csv(HISTORY_CSV_FILE)
    return None


def clear_history() -> None:
    """Delete the prediction history CSV."""
    if HISTORY_CSV_FILE.exists():
        HISTORY_CSV_FILE.unlink()


# ── 7. EXPORT HELPERS ─────────────────────────────────────────────────────────

def results_to_csv_bytes(results_df: pd.DataFrame) -> bytes:
    """Return results DataFrame as UTF-8 CSV bytes (for Streamlit download)."""
    return results_df.to_csv(index=False).encode("utf-8")


def history_to_csv_bytes() -> bytes | None:
    """Return prediction history as UTF-8 CSV bytes or None."""
    hist = load_history()
    if hist is None:
        return None
    return hist.to_csv(index=False).encode("utf-8")


# ── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_pipeline       import run_full_pipeline
    from src.feature_engineering import run_feature_pipeline
    from src.ml_training         import train_and_compare_all
    from sklearn.model_selection import train_test_split

    print("Running predictor smoke-test …")
    result = run_full_pipeline()
    X, y   = result["X"], result["y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    fp = run_feature_pipeline(X_train, y_train, X_test, k_best=50)

    comp = train_and_compare_all(
        fp["X_train_final"], y_train,
        fp["X_test_final"],  y_test,
        apply_smote_flag=True, run_cv=False,
    )

    bundle = build_artefact_bundle(
        best_model    = comp["best_model"],
        model_name    = comp["best_model_name"],
        feature_names = fp["feature_names"],
        scaler        = fp["scaler"],
        selectors     = fp["selectors"],
        fp_report     = fp["report"],
        train_metrics = comp["best_metrics"],
        smote_report  = comp["smote_report"],
        comparison_df = comp["comparison_df"],
    )

    path = save_artefact(bundle)
    print(f"\nBundle saved to: {path}")

    loaded = load_artefact(path)
    print(f"Bundle loaded.  Model: {loaded['model_name']}")

    # Predict on first 5 test rows (using original X_test before feature pipeline)
    sample = X_test.head(5).copy()
    preds  = predict_dataframe(sample, loaded)
    print("\n=== SAMPLE PREDICTIONS ===")
    print(preds[["row_index", "prediction_label", "confidence"]].to_string(index=False))

    # Append to history
    append_to_history(preds, source="smoke-test")
    print(f"\nHistory saved to: {HISTORY_CSV_FILE}")

    meta = load_metadata()
    print(f"\n=== METADATA ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")
