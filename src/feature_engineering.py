"""
feature_engineering.py
=======================
Feature engineering, selection, and dimensionality reduction for the
Signal Pass/Fail Classification Capstone Project.

Strategy for 590 signal features
---------------------------------
With ~590 raw signal columns and only 1,567 rows the ratio of features to
samples is extremely high.  A multi-stage funnel is applied:

  Stage 1 – Variance Threshold
      Remove features whose variance is below a configurable threshold
      (default = 0.01).  Near-constant signals carry no discriminative
      information and would bloat the model.

  Stage 2 – Correlation Pruning
      Remove one of each pair of features whose Pearson correlation
      exceeds a configurable threshold (default |r| > 0.95).
      Highly correlated features are redundant; keeping both wastes
      capacity and inflates feature importance scores.

  Stage 3 – Univariate Feature Selection (SelectKBest / f_classif)
      Score each remaining feature against the target using the
      ANOVA F-statistic.  Keep the top-K features (default K = 80).
      This removes features that individually have no signal.

  Stage 4 – (Optional) PCA
      When requested (e.g. for 2-D / 3-D scatter visualisation) the
      selected features are projected into principal-component space.
      PCA is NOT applied to the training data fed into classifiers unless
      explicitly requested via use_pca=True, because tree-based models
      handle high-dimensional tabular data well in their native space and
      PCA destroys feature interpretability.

All transformers are fit ONLY on training data and applied to test data
to prevent data leakage.
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")


# ── Constants ────────────────────────────────────────────────────────────────
DEFAULT_VARIANCE_THRESHOLD  = 0.01
DEFAULT_CORRELATION_THRESHOLD = 0.95
DEFAULT_K_BEST              = 80
DEFAULT_PCA_COMPONENTS      = 2      # for visualisation only


# ── 1. VARIANCE THRESHOLD ────────────────────────────────────────────────────

def remove_low_variance(
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame | None = None,
    threshold: float = DEFAULT_VARIANCE_THRESHOLD,
) -> tuple:
    """
    Remove features with variance below `threshold`.

    Parameters
    ----------
    X_train   : training feature matrix
    X_test    : optional test feature matrix (same transform applied)
    threshold : variance cut-off (default 0.01)

    Returns
    -------
    (X_train_filtered, X_test_filtered_or_None, selector, removed_cols)
    """
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X_train)

    kept_mask = selector.get_support()
    kept_cols = X_train.columns[kept_mask].tolist()
    removed   = X_train.columns[~kept_mask].tolist()

    X_train_out = pd.DataFrame(
        selector.transform(X_train), columns=kept_cols, index=X_train.index
    )
    X_test_out = None
    if X_test is not None:
        X_test_out = pd.DataFrame(
            selector.transform(X_test), columns=kept_cols, index=X_test.index
        )

    return X_train_out, X_test_out, selector, removed


# ── 2. CORRELATION PRUNING ───────────────────────────────────────────────────

def remove_correlated_features(
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame | None = None,
    threshold: float = DEFAULT_CORRELATION_THRESHOLD,
) -> tuple:
    """
    Remove one of each pair of highly correlated features (|r| > threshold).
    The feature that is dropped from each pair is the one that appears later
    in the column order (i.e. the first-encountered feature is kept).

    Parameters
    ----------
    threshold : absolute Pearson-r cut-off (default 0.95)

    Returns
    -------
    (X_train_filtered, X_test_filtered_or_None, kept_cols, dropped_cols)
    """
    corr_matrix = X_train.corr().abs()
    upper       = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

    kept_cols = [c for c in X_train.columns if c not in to_drop]

    X_train_out = X_train[kept_cols].copy()
    X_test_out  = X_test[kept_cols].copy() if X_test is not None else None

    return X_train_out, X_test_out, kept_cols, to_drop


# ── 3. SELECTKBEST ───────────────────────────────────────────────────────────

def select_k_best(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test:  pd.DataFrame | None = None,
    k: int  = DEFAULT_K_BEST,
) -> tuple:
    """
    Keep the top-k features ranked by ANOVA F-statistic against the target.

    Parameters
    ----------
    k : number of features to keep

    Returns
    -------
    (X_train_selected, X_test_selected_or_None, selector, selected_cols, scores_df)
    """
    k = min(k, X_train.shape[1])   # guard against k > available features
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X_train, y_train)

    kept_mask     = selector.get_support()
    selected_cols = X_train.columns[kept_mask].tolist()

    X_train_out = pd.DataFrame(
        selector.transform(X_train), columns=selected_cols, index=X_train.index
    )
    X_test_out = None
    if X_test is not None:
        X_test_out = pd.DataFrame(
            selector.transform(X_test), columns=selected_cols, index=X_test.index
        )

    # Build a scores DataFrame for reporting / visualisation
    scores_df = pd.DataFrame({
        "feature" : X_train.columns,
        "f_score" : selector.scores_,
        "p_value" : selector.pvalues_,
    }).sort_values("f_score", ascending=False).reset_index(drop=True)
    scores_df["selected"] = scores_df["feature"].isin(selected_cols)

    return X_train_out, X_test_out, selector, selected_cols, scores_df


# ── 4. SCALING ───────────────────────────────────────────────────────────────

def scale_features(
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame | None = None,
    method: str = "robust",
) -> tuple:
    """
    Scale numeric features.

    Parameters
    ----------
    method : 'robust' (default, handles outliers well) | 'standard'

    RobustScaler is preferred here because industrial signal data frequently
    contains outliers from sensor faults or transient events.

    Returns
    -------
    (X_train_scaled, X_test_scaled_or_None, scaler)
    """
    scaler = RobustScaler() if method == "robust" else StandardScaler()
    cols   = X_train.columns.tolist()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=cols, index=X_train.index
    )
    X_test_scaled = None
    if X_test is not None:
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test), columns=cols, index=X_test.index
        )

    return X_train_scaled, X_test_scaled, scaler


# ── 5. PCA (VISUALISATION / OPTIONAL REDUCTION) ──────────────────────────────

def apply_pca(
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame | None = None,
    n_components: int = DEFAULT_PCA_COMPONENTS,
    explained_variance_target: float = None,
) -> tuple:
    """
    Apply PCA.  Used for 2-D / 3-D scatter plots and optionally as a
    dimensionality-reduction step before linear classifiers.

    Parameters
    ----------
    n_components              : fixed number of components (used when
                                explained_variance_target is None)
    explained_variance_target : if given (e.g. 0.95) choose the minimum
                                number of components that explain this
                                fraction of variance

    Returns
    -------
    (X_train_pca, X_test_pca_or_None, pca_object, explained_variance_ratio)
    """
    if explained_variance_target is not None:
        pca = PCA(n_components=explained_variance_target, svd_solver="full")
    else:
        n_components = min(n_components, X_train.shape[1], X_train.shape[0] - 1)
        pca = PCA(n_components=n_components)

    X_train_pca = pca.fit_transform(X_train)
    col_names   = [f"PC{i+1}" for i in range(X_train_pca.shape[1])]
    X_train_pca = pd.DataFrame(X_train_pca, columns=col_names, index=X_train.index)

    X_test_pca = None
    if X_test is not None:
        X_test_pca = pd.DataFrame(
            pca.transform(X_test), columns=col_names, index=X_test.index
        )

    return X_train_pca, X_test_pca, pca, pca.explained_variance_ratio_


# ── 6. FULL FEATURE PIPELINE ─────────────────────────────────────────────────

def run_feature_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test:  pd.DataFrame | None = None,
    variance_threshold:   float = DEFAULT_VARIANCE_THRESHOLD,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    k_best: int   = DEFAULT_K_BEST,
    scale_method: str   = "robust",
    use_pca: bool       = False,
    pca_components: int = DEFAULT_PCA_COMPONENTS,
    verbose: bool       = False,
) -> dict:
    """
    Run the full feature engineering pipeline.

    Stages
    ------
    1. Variance threshold filtering
    2. Correlation pruning
    3. SelectKBest (univariate F-test)
    4. RobustScaler normalisation
    5. (Optional) PCA

    All transformers are fit on X_train only.

    Returns
    -------
    dict with keys:
        X_train_final, X_test_final       – processed matrices
        X_train_pca, X_test_pca           – PCA projections (if use_pca)
        feature_names                     – final selected feature names
        scores_df                         – univariate F-scores
        scaler                            – fitted scaler
        pca                               – fitted PCA object (if use_pca)
        report                            – summary dict
        selectors                         – dict of fitted selector objects
    """
    report    = {}
    selectors = {}

    # ── Stage 1: Variance Threshold ──────────────────────────────────────
    X_tr, X_te, vt_sel, removed_var = remove_low_variance(
        X_train, X_test, threshold=variance_threshold
    )
    selectors["variance_threshold"] = vt_sel
    report["after_variance_threshold"] = {
        "kept"   : X_tr.shape[1],
        "removed": len(removed_var),
    }
    if verbose:
        print(f"[Variance]     kept={X_tr.shape[1]}  removed={len(removed_var)}")

    # ── Stage 2: Correlation Pruning ─────────────────────────────────────
    X_tr, X_te, kept_corr, dropped_corr = remove_correlated_features(
        X_tr, X_te, threshold=correlation_threshold
    )
    report["after_correlation_pruning"] = {
        "kept"   : len(kept_corr),
        "removed": len(dropped_corr),
    }
    if verbose:
        print(f"[Correlation]  kept={len(kept_corr)}  removed={len(dropped_corr)}")

    # ── Stage 3: SelectKBest ─────────────────────────────────────────────
    X_tr, X_te, kb_sel, selected_cols, scores_df = select_k_best(
        X_tr, y_train, X_te, k=k_best
    )
    selectors["kbest"] = kb_sel
    report["after_kbest"] = {
        "kept"   : len(selected_cols),
        "k_param": k_best,
    }
    if verbose:
        print(f"[SelectKBest]  kept={len(selected_cols)}")

    # ── Stage 4: Scaling ─────────────────────────────────────────────────
    X_tr_scaled, X_te_scaled, scaler = scale_features(X_tr, X_te, method=scale_method)
    report["scaling_method"] = scale_method
    if verbose:
        print(f"[Scaler]       method={scale_method}  shape={X_tr_scaled.shape}")

    # ── Stage 5: PCA (optional) ──────────────────────────────────────────
    pca_obj      = None
    X_tr_pca     = None
    X_te_pca     = None
    evr          = None

    # Always produce a 2-D PCA for visualisation regardless of use_pca flag
    X_tr_vis, X_te_vis, pca_vis, evr_vis = apply_pca(
        X_tr_scaled, X_te_scaled, n_components=2
    )
    report["pca_2d_variance_explained"] = float(np.sum(evr_vis))

    if use_pca:
        X_tr_pca, X_te_pca, pca_obj, evr = apply_pca(
            X_tr_scaled, X_te_scaled, n_components=pca_components
        )
        report["pca_components"] = pca_components
        report["pca_variance_explained"] = float(np.sum(evr))
        if verbose:
            print(f"[PCA]          components={pca_components}  var_explained={np.sum(evr):.3f}")

        # Override final matrices with PCA output
        X_train_final = X_tr_pca
        X_test_final  = X_te_pca
    else:
        X_train_final = X_tr_scaled
        X_test_final  = X_te_scaled

    report["final_feature_count"] = X_train_final.shape[1]
    report["final_feature_names"] = X_train_final.columns.tolist()

    return {
        "X_train_final"    : X_train_final,
        "X_test_final"     : X_test_final,
        "X_train_pca_2d"   : X_tr_vis,
        "X_test_pca_2d"    : X_te_vis,
        "pca_2d"           : pca_vis,
        "pca_2d_evr"       : evr_vis,
        "X_train_pca"      : X_tr_pca,
        "X_test_pca"       : X_te_pca,
        "pca"              : pca_obj,
        "pca_evr"          : evr,
        "feature_names"    : X_train_final.columns.tolist(),
        "scores_df"        : scores_df,
        "scaler"           : scaler,
        "report"           : report,
        "selectors"        : selectors,
    }


# ── 7. CORRELATION MATRIX HELPER ─────────────────────────────────────────────

def compute_top_correlations(
    X: pd.DataFrame,
    y: pd.Series,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Compute the absolute Pearson correlation of each feature with the target,
    return the top-N as a sorted DataFrame.

    Useful for the EDA / visualisation section of the dashboard.
    """
    target_corr = X.corrwith(y.rename("target")).abs()
    df_corr = pd.DataFrame({
        "feature"             : target_corr.index,
        "abs_corr_with_target": target_corr.values,
    }).sort_values("abs_corr_with_target", ascending=False).head(top_n).reset_index(drop=True)
    return df_corr


# ── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_pipeline import run_full_pipeline
    from sklearn.model_selection import train_test_split

    print("Running feature pipeline smoke-test …")
    result = run_full_pipeline()
    X, y   = result["X"], result["y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    fp = run_feature_pipeline(
        X_train, y_train, X_test,
        k_best=50, verbose=True
    )

    print("\n=== FEATURE PIPELINE REPORT ===")
    for k, v in fp["report"].items():
        print(f"  {k:<35}: {v}")

    print("\n=== TOP 10 FEATURES BY F-SCORE ===")
    print(fp["scores_df"].head(10).to_string(index=False))
