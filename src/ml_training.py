"""
ml_training.py
==============
Machine-learning training, class-imbalance handling, model comparison,
and evaluation for the Signal Pass/Fail Classification Capstone Project.

Models trained
--------------
1. Logistic Regression        – fast, interpretable baseline
2. Random Forest              – robust ensemble, handles non-linearity
3. Gradient Boosting (sklearn)– sequential boosting baseline
4. XGBoost                    – high-performance gradient boosting
5. LightGBM                   – fast gradient boosting, good on imbalanced data
6. Support Vector Machine     – effective in high-dimensional spaces

Class-imbalance strategy
------------------------
Dataset has ~104 Pass vs ~1,463 Fail (≈14:1 ratio).

Approach: SMOTE (Synthetic Minority Over-sampling Technique)
  - Generates synthetic PASS samples in feature space rather than simply
    duplicating existing ones.
  - Applied ONLY to the training split to prevent data leakage.
  - Combined with class_weight='balanced' in applicable models as a
    complementary signal.

Metrics used
------------
Because the dataset is heavily imbalanced, accuracy alone is misleading.
Primary metrics:
  - ROC-AUC         : overall discrimination ability
  - F1 (macro)      : balanced precision/recall across both classes
  - MCC             : Matthews Correlation Coefficient – single robust
                      metric for imbalanced binary classification
  - Precision / Recall per class
  - Confusion matrix
"""

import warnings
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm             import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics         import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score,
    matthews_corrcoef, confusion_matrix,
    classification_report,
)
from imblearn.over_sampling  import SMOTE
from imblearn.pipeline       import Pipeline as ImbPipeline

try:
    from xgboost  import XGBClassifier as _XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

warnings.filterwarnings("ignore")

# ── Random seed ──────────────────────────────────────────────────────────────
RANDOM_STATE = 42


# ── XGBoost label-mapping wrapper ────────────────────────────────────────────
# XGBoost (≥ 2.0) requires labels in [0, 1] for binary classification.
# Our target uses {-1, 1}.  This thin wrapper maps -1→0 on fit/predict
# and maps 0→-1 on the way back out, keeping the rest of the pipeline clean.

if XGBOOST_AVAILABLE:
    import sklearn.base as _skbase

    class XGBClassifier(_skbase.BaseEstimator, _skbase.ClassifierMixin):
        """XGBoost wrapper that accepts {-1, 1} labels."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self._clf   = _XGBClassifier(**kwargs)

        def get_params(self, deep=True):
            return dict(self.kwargs)

        def set_params(self, **params):
            self.kwargs.update(params)
            self._clf   = _XGBClassifier(**self.kwargs)
            return self

        def _map(self, y):
            """Map {-1, 1} → {0, 1}."""
            return np.where(np.array(y) == -1, 0, 1)

        def _unmap(self, y):
            """Map {0, 1} → {-1, 1}."""
            return np.where(np.array(y) == 0, -1, 1)

        def fit(self, X, y, **kw):
            self.classes_ = np.array([-1, 1])
            self._clf.fit(X, self._map(y), **kw)
            return self

        def predict(self, X):
            return self._unmap(self._clf.predict(X))

        def predict_proba(self, X):
            # columns stay [P(class=0→FAIL), P(class=1→PASS)]
            return self._clf.predict_proba(X)

        @property
        def feature_importances_(self):
            return self._clf.feature_importances_


# ── 1. MODEL DEFINITIONS ─────────────────────────────────────────────────────

def get_model_definitions() -> dict:
    """
    Return a dictionary of model_name -> unfitted estimator.
    All models have balanced class-weight where the parameter exists.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            verbosity=0,
        )

    if LGBM_AVAILABLE:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=-1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )

    return models


# ── 2. SMOTE RESAMPLING ───────────────────────────────────────────────────────

def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Apply SMOTE to the training data only.

    Parameters
    ----------
    k_neighbors : number of nearest neighbours for SMOTE (default 5).
                  Automatically reduced if the minority class is very small.

    Returns
    -------
    (X_resampled, y_resampled, report_dict)
    """
    # Adjust k if minority class is very small
    min_class_size = y_train.value_counts().min()
    k = min(k_neighbors, min_class_size - 1)
    k = max(k, 1)

    smote = SMOTE(k_neighbors=k, random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    before = dict(y_train.value_counts())
    after  = dict(pd.Series(y_res).value_counts())

    report = {
        "method"         : "SMOTE",
        "k_neighbors"    : k,
        "before_counts"  : {str(k): int(v) for k, v in before.items()},
        "after_counts"   : {str(k): int(v) for k, v in after.items()},
        "samples_added"  : len(X_res) - len(X_train),
    }

    X_res = pd.DataFrame(X_res, columns=X_train.columns)
    y_res = pd.Series(y_res, name=y_train.name)

    return X_res, y_res, report


# ── 3. SINGLE MODEL TRAINING ──────────────────────────────────────────────────

def train_single_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple:
    """
    Fit a single model and return (fitted_model, training_time_seconds).
    """
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = round(time.time() - t0, 3)
    return model, elapsed


# ── 4. EVALUATION ────────────────────────────────────────────────────────────

def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
) -> dict:
    """
    Compute a comprehensive set of evaluation metrics on the test set.

    Returns
    -------
    dict with all metrics plus confusion matrix and classification report.
    """
    y_pred = model.predict(X_test)

    # Probability scores for AUC
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = y_pred.astype(float)

    # Map -1/1 labels to 0/1 for AUC computation
    y_test_bin = (y_test == 1).astype(int)
    y_pred_bin = (y_pred == 1).astype(int)

    try:
        auc = roc_auc_score(y_test_bin, y_prob)
    except Exception:
        auc = float("nan")

    metrics = {
        "model_name"       : model_name,
        "accuracy"         : round(accuracy_score(y_test, y_pred), 4),
        "f1_macro"         : round(f1_score(y_test, y_pred, average="macro"), 4),
        "f1_pass"          : round(f1_score(y_test, y_pred, pos_label=1, average="binary"), 4),
        "f1_fail"          : round(f1_score(y_test, y_pred, pos_label=-1, average="binary"), 4),
        "precision_pass"   : round(precision_score(y_test, y_pred, pos_label=1, average="binary", zero_division=0), 4),
        "recall_pass"      : round(recall_score(y_test, y_pred, pos_label=1, average="binary", zero_division=0), 4),
        "precision_fail"   : round(precision_score(y_test, y_pred, pos_label=-1, average="binary", zero_division=0), 4),
        "recall_fail"      : round(recall_score(y_test, y_pred, pos_label=-1, average="binary", zero_division=0), 4),
        "roc_auc"          : round(auc, 4) if not np.isnan(auc) else None,
        "mcc"              : round(matthews_corrcoef(y_test, y_pred), 4),
        "confusion_matrix" : confusion_matrix(y_test, y_pred, labels=[-1, 1]).tolist(),
        "classification_report": classification_report(y_test, y_pred, target_names=["FAIL(-1)", "PASS(1)"]),
        "y_pred"           : y_pred.tolist(),
        "y_prob"           : y_prob.tolist() if hasattr(y_prob, "tolist") else list(y_prob),
    }
    return metrics


# ── 5. CROSS-VALIDATION ───────────────────────────────────────────────────────

def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
    apply_smote_cv: bool = True,
) -> dict:
    """
    Stratified k-fold cross-validation with optional SMOTE inside each fold.

    When apply_smote_cv=True each fold's training split is independently
    resampled, preventing leakage of synthetic samples into validation folds.

    Returns
    -------
    dict: mean and std of accuracy, f1_macro, roc_auc across folds.
    """
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    fold_metrics = {
        "accuracy" : [],
        "f1_macro" : [],
        "roc_auc"  : [],
        "mcc"      : [],
    }

    import sklearn.base as skbase

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_fold_train = X.iloc[train_idx]
        y_fold_train = y.iloc[train_idx]
        X_fold_val   = X.iloc[val_idx]
        y_fold_val   = y.iloc[val_idx]

        if apply_smote_cv:
            try:
                X_fold_train, y_fold_train, _ = apply_smote(X_fold_train, y_fold_train)
            except Exception:
                pass  # fall back to unbalanced if SMOTE fails on this fold

        fold_model = skbase.clone(model)
        fold_model.fit(X_fold_train, y_fold_train)

        y_pred  = fold_model.predict(X_fold_val)
        y_test_bin = (y_fold_val == 1).astype(int)

        if hasattr(fold_model, "predict_proba"):
            y_prob = fold_model.predict_proba(X_fold_val)[:, 1]
        else:
            y_prob = y_pred.astype(float)

        fold_metrics["accuracy"].append(accuracy_score(y_fold_val, y_pred))
        fold_metrics["f1_macro"].append(f1_score(y_fold_val, y_pred, average="macro"))
        fold_metrics["mcc"].append(matthews_corrcoef(y_fold_val, y_pred))
        try:
            fold_metrics["roc_auc"].append(roc_auc_score(y_test_bin, y_prob))
        except Exception:
            fold_metrics["roc_auc"].append(float("nan"))

    cv_results = {}
    for metric, values in fold_metrics.items():
        clean = [v for v in values if not np.isnan(v)]
        cv_results[f"cv_{metric}_mean"] = round(float(np.mean(clean)), 4) if clean else None
        cv_results[f"cv_{metric}_std"]  = round(float(np.std(clean)), 4)  if clean else None

    cv_results["cv_folds"] = cv_folds
    return cv_results


# ── 6. COMPARE ALL MODELS ─────────────────────────────────────────────────────

def train_and_compare_all(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test:  pd.DataFrame,
    y_test:  pd.Series,
    apply_smote_flag: bool  = True,
    run_cv:           bool  = True,
    cv_folds:         int   = 5,
    progress_callback = None,   # callable(model_name, step, total)
) -> dict:
    """
    Train all models, evaluate on the hold-out test set, optionally cross-validate.

    Parameters
    ----------
    apply_smote_flag : apply SMOTE to training data before fitting
    run_cv           : run stratified k-fold CV (slower but more robust)
    cv_folds         : number of CV folds
    progress_callback: optional callable for progress reporting in UI

    Returns
    -------
    dict with keys:
        results       – list of per-model metric dicts
        smote_report  – SMOTE statistics (if applied)
        best_model_name
        best_model
        best_metrics
        comparison_df – pd.DataFrame of all models' headline metrics
        trained_models – dict of {name: fitted_model}
    """
    models        = get_model_definitions()
    total         = len(models)
    results       = []
    trained       = {}
    smote_report  = {}

    # ── Apply SMOTE once to whole training set ──────────────────────────
    X_tr_fit = X_train.copy()
    y_tr_fit = y_train.copy()

    if apply_smote_flag:
        try:
            X_tr_fit, y_tr_fit, smote_report = apply_smote(X_tr_fit, y_tr_fit)
        except Exception as e:
            smote_report = {"error": str(e), "method": "SMOTE (failed)"}

    # ── Train & evaluate each model ────────────────────────────────────
    for idx, (name, model) in enumerate(models.items(), start=1):
        if progress_callback:
            progress_callback(name, idx, total)

        # Train
        fitted_model, train_time = train_single_model(model, X_tr_fit, y_tr_fit)
        trained[name] = fitted_model

        # Hold-out evaluation
        metrics = evaluate_model(fitted_model, X_test, y_test, model_name=name)
        metrics["train_time_sec"] = train_time

        # Cross-validation
        if run_cv:
            try:
                cv_res = cross_validate_model(
                    model, X_train, y_train,   # use original (unsmoted) for CV
                    cv_folds=cv_folds,
                    apply_smote_cv=apply_smote_flag,
                )
                metrics.update(cv_res)
            except Exception as e:
                metrics["cv_error"] = str(e)

        results.append(metrics)

    # ── Build comparison DataFrame ─────────────────────────────────────
    headline_cols = [
        "model_name", "accuracy", "f1_macro",
        "f1_pass", "recall_pass", "precision_pass",
        "roc_auc", "mcc", "train_time_sec",
    ]
    comp_rows = []
    for r in results:
        row = {c: r.get(c) for c in headline_cols}
        row["cv_f1_mean"] = r.get("cv_f1_macro_mean")
        row["cv_auc_mean"] = r.get("cv_roc_auc_mean")
        comp_rows.append(row)

    comparison_df = pd.DataFrame(comp_rows)

    # ── Select best model (by ROC-AUC, fallback to F1-macro) ──────────
    if comparison_df["roc_auc"].notna().any():
        best_idx = comparison_df["roc_auc"].idxmax()
    else:
        best_idx = comparison_df["f1_macro"].idxmax()

    best_name    = comparison_df.loc[best_idx, "model_name"]
    best_metrics = results[best_idx]
    best_model   = trained[best_name]

    return {
        "results"          : results,
        "smote_report"     : smote_report,
        "best_model_name"  : best_name,
        "best_model"       : best_model,
        "best_metrics"     : best_metrics,
        "comparison_df"    : comparison_df,
        "trained_models"   : trained,
    }


# ── 7. ROC CURVE DATA ─────────────────────────────────────────────────────────

def get_roc_curve_data(
    trained_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """
    Compute ROC curve (fpr, tpr, threshold) for each trained model.
    Returns dict keyed by model name.
    """
    from sklearn.metrics import roc_curve
    y_test_bin = (y_test == 1).astype(int)
    roc_data   = {}

    for name, model in trained_models.items():
        try:
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                y_prob = model.decision_function(X_test)
            else:
                continue
            fpr, tpr, thresholds = roc_curve(y_test_bin, y_prob)
            auc = roc_auc_score(y_test_bin, y_prob)
            roc_data[name] = {
                "fpr"        : fpr.tolist(),
                "tpr"        : tpr.tolist(),
                "thresholds" : thresholds.tolist(),
                "auc"        : round(float(auc), 4),
            }
        except Exception:
            continue

    return roc_data


# ── 8. FEATURE IMPORTANCE ─────────────────────────────────────────────────────

def get_feature_importance(
    model,
    feature_names: list,
    top_n: int = 20,
) -> pd.DataFrame | None:
    """
    Extract feature importances from tree-based models or coefficients
    from linear models.

    Returns pd.DataFrame with columns ['feature', 'importance'] or None.
    """
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        if coef.ndim > 1:
            importances = np.abs(coef).mean(axis=0)
        else:
            importances = np.abs(coef)

    if importances is None:
        return None

    df = pd.DataFrame({
        "feature"   : feature_names[:len(importances)],
        "importance": importances,
    }).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    return df


# ── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_pipeline      import run_full_pipeline
    from src.feature_engineering import run_feature_pipeline
    from sklearn.model_selection import train_test_split

    print("Running ML training smoke-test …")
    result = run_full_pipeline()
    X, y   = result["X"], result["y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    fp = run_feature_pipeline(X_train, y_train, X_test, k_best=50)
    X_train_f = fp["X_train_final"]
    X_test_f  = fp["X_test_final"]

    comp = train_and_compare_all(
        X_train_f, y_train, X_test_f, y_test,
        apply_smote_flag=True, run_cv=False,
    )

    print("\n=== MODEL COMPARISON ===")
    print(comp["comparison_df"][["model_name", "accuracy", "f1_macro", "roc_auc", "mcc"]].to_string(index=False))
    print(f"\nBest model: {comp['best_model_name']}")
    print(f"ROC-AUC   : {comp['best_metrics']['roc_auc']}")
    print(f"MCC       : {comp['best_metrics']['mcc']}")
