"""
app.py  –  Signal Pass/Fail Classifier  |  Streamlit Dashboard
==============================================================
Capstone Project  |  Industrial Signal Quality Prediction

Tabs
----
1. Overview          – project summary, dataset status
2. Data Explorer     – upload data, statistics, raw preview
3. EDA               – distributions, class balance, correlations, PCA scatter
4. Feature Analysis  – feature importance, F-scores, variance chart
5. Model Training    – trigger training, SMOTE info, live progress
6. Model Comparison  – metric table, ROC curves, confusion matrices
7. Predict           – batch CSV upload OR manual feature entry
8. Prediction History– browseable log, download button
9. Documentation     – methodology, leakage notes, references
"""

import sys
import warnings
from pathlib import Path

# ── make src/ importable regardless of cwd ───────────────────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# ── project modules ──────────────────────────────────────────────────────────
from src.data_pipeline       import (
    run_full_pipeline, load_raw_data, find_dataset,
    get_dataset_statistics, TARGET_COL, TIME_COL,
)
from src.feature_engineering import run_feature_pipeline, compute_top_correlations
from src.ml_training         import (
    train_and_compare_all, get_roc_curve_data, get_feature_importance,
)
from src.predictor           import (
    build_artefact_bundle, save_artefact, load_artefact,
    artefact_exists, load_metadata,
    predict_dataframe, predict_single,
    append_to_history, load_history, clear_history,
    results_to_csv_bytes, history_to_csv_bytes,
    ARTEFACT_FILE,
)

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Signal Quality Classifier",
    page_icon   = "⚡",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title   { font-size:2.4rem; font-weight:800; color:#1e3a5f; }
    .sub-title    { font-size:1.1rem; color:#555; margin-bottom:1rem; }
    .pass-badge   { background:#d4edda; color:#155724; padding:6px 14px;
                    border-radius:20px; font-weight:700; font-size:1.1rem; }
    .fail-badge   { background:#f8d7da; color:#721c24; padding:6px 14px;
                    border-radius:20px; font-weight:700; font-size:1.1rem; }
    .metric-card  { background:#f0f4ff; border-radius:10px; padding:14px;
                    text-align:center; border:1px solid #c8d8ff; }
    .section-hdr  { font-size:1.25rem; font-weight:700; color:#1e3a5f;
                    border-bottom:2px solid #1e3a5f; padding-bottom:4px;
                    margin-bottom:12px; }
    div[data-testid="stMetricValue"] { font-size:1.6rem !important; font-weight:700; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# SESSION-STATE HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _init_state():
    defaults = {
        "pipeline_result" : None,   # output of run_full_pipeline
        "feature_result"  : None,   # output of run_feature_pipeline
        "training_result" : None,   # output of train_and_compare_all
        "bundle"          : None,   # loaded / built artefact bundle
        "roc_data"        : None,
        "uploaded_df"     : None,   # user-uploaded CSV for prediction
        "pred_results"    : None,   # last prediction results DataFrame
        "dataset_path"    : None,   # path used for this session
        "k_best"          : 80,
        "test_size"       : 0.20,
        "run_cv"          : False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/circuit.png", width=64)
    st.markdown("### ⚡ Signal Classifier")
    st.markdown("---")

    # Dataset upload
    st.markdown("**Upload Dataset**")
    uploaded_csv = st.file_uploader(
        "Drop signal-data.csv here", type=["csv"], key="main_csv_upload"
    )

    # Training settings
    st.markdown("---")
    st.markdown("**Training Settings**")
    k_best_val  = st.slider("Top-K features (SelectKBest)", 20, 150, 80, 10)
    test_size   = st.slider("Test split size", 0.10, 0.40, 0.20, 0.05)
    run_cv_flag = st.checkbox("Run Cross-Validation (slower)", value=False)

    st.session_state["k_best"]     = k_best_val
    st.session_state["test_size"]  = test_size
    st.session_state["run_cv"]     = run_cv_flag

    st.markdown("---")

    # Model status
    if artefact_exists():
        meta = load_metadata()
        st.success("✅ Trained model on disk")
        if meta:
            st.caption(f"Model : **{meta.get('model_name','?')}**")
            st.caption(f"AUC   : **{meta.get('test_roc_auc','?')}**")
            st.caption(f"Saved : {meta.get('saved_at','?')[:19]}")
    else:
        st.warning("⚠️ No trained model found")

    st.markdown("---")
    st.caption("Capstone Project  |  Signal Quality Prediction")


# ════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def cached_pipeline(csv_bytes: bytes | None, csv_name: str | None):
    """Run full data pipeline, cached by file content."""
    import io
    if csv_bytes is not None:
        df = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False)
        import tempfile, os
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(csv_bytes)
            tmp_path = tmp.name
        result = run_full_pipeline(tmp_path)
        os.unlink(tmp_path)
    else:
        result = run_full_pipeline()   # looks in project root / data/
    return result


# Determine data source
csv_bytes = uploaded_csv.read() if uploaded_csv else None
csv_name  = uploaded_csv.name   if uploaded_csv else None

pipeline_ok = False
pipeline_err = None

try:
    pr = cached_pipeline(csv_bytes, csv_name)
    st.session_state["pipeline_result"] = pr
    pipeline_ok = True
except FileNotFoundError as e:
    pipeline_err = str(e)
except Exception as e:
    pipeline_err = str(e)


# ════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════

tabs = st.tabs([
    "🏠 Overview",
    "📂 Data Explorer",
    "📊 EDA",
    "🔬 Feature Analysis",
    "🤖 Model Training",
    "📈 Model Comparison",
    "🔮 Predict",
    "📜 History",
    "📚 Documentation",
])

TAB_OVERVIEW, TAB_DATA, TAB_EDA, TAB_FEAT, TAB_TRAIN, TAB_COMPARE, \
    TAB_PREDICT, TAB_HISTORY, TAB_DOCS = tabs


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 – OVERVIEW
# ════════════════════════════════════════════════════════════════════════════

with TAB_OVERVIEW:
    st.markdown('<div class="main-title">⚡ Signal Quality Prediction System</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Industrial signal classification using machine learning — Capstone Project</div>',
                unsafe_allow_html=True)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    if pipeline_ok:
        s = pr["stats"]
        col1.metric("Total Records",   f"{s['n_rows']:,}")
        col2.metric("Total Features",  f"{s['n_cols'] - 2:,}")   # minus Time & target
        col3.metric("Missing Values",  f"{s['n_missing']:,}  ({s['missing_pct']}%)")

        col4, col5, col6 = st.columns(3)
        col4.metric("PASS records",  f"{s.get('pass_count', 0):,}", delta="Minority class")
        col5.metric("FAIL records",  f"{s.get('fail_count', 0):,}", delta="Majority class")
        col6.metric("Imbalance ratio", f"1 : {s.get('imbalance_ratio', '?')}")
    else:
        st.error(f"Dataset not loaded: {pipeline_err}")
        st.info("👈 Use the sidebar to upload **signal-data.csv** or place it in the project root folder.")

    st.markdown("---")
    st.markdown("### Project Workflow")
    workflow_cols = st.columns(5)
    steps = [
        ("1️⃣", "Data Ingestion", "Load & validate CSV"),
        ("2️⃣", "Preprocessing",  "Clean, impute, engineer features"),
        ("3️⃣", "SMOTE",          "Handle class imbalance"),
        ("4️⃣", "ML Training",    "6 models, cross-validation"),
        ("5️⃣", "Prediction",     "Batch or single record"),
    ]
    for col, (icon, title, desc) in zip(workflow_cols, steps):
        col.markdown(f"""
        <div class="metric-card">
            <div style="font-size:1.8rem">{icon}</div>
            <div style="font-weight:700;margin:4px 0">{title}</div>
            <div style="font-size:0.82rem;color:#555">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    if pipeline_ok:
        st.markdown("---")
        st.markdown("### Validation Results")
        for msg in pr["validation"]["messages"]:
            icon = "✅" if msg.startswith("OK") else ("⚠️" if "WARNING" in msg else "❌")
            st.markdown(f"{icon} `{msg}`")


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 – DATA EXPLORER
# ════════════════════════════════════════════════════════════════════════════

with TAB_DATA:
    st.markdown('<div class="section-hdr">📂 Dataset Explorer</div>', unsafe_allow_html=True)

    if not pipeline_ok:
        st.error(pipeline_err)
        st.stop()

    raw_df = pr["raw_df"]
    s      = pr["stats"]

    # ── Headline stats ────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows",         f"{s['n_rows']:,}")
    c2.metric("Columns",      f"{s['n_cols']:,}")
    c3.metric("Missing vals", f"{s['n_missing']:,}")
    c4.metric("Duplicates",   f"{s['n_duplicates']:,}")

    st.markdown("---")
    tab_raw, tab_stats, tab_missing, tab_types = st.tabs(
        ["Raw Preview", "Descriptive Stats", "Missing Values", "Data Types"]
    )

    with tab_raw:
        n_rows = st.slider("Rows to preview", 5, 100, 20)
        st.dataframe(raw_df.head(n_rows), use_container_width=True)
        st.caption(f"Shape: {raw_df.shape}")

    with tab_stats:
        num_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            desc = raw_df[num_cols].describe().T
            desc = desc.round(4)
            st.dataframe(desc, use_container_width=True)

    with tab_missing:
        miss = s["missing_per_col"]
        if len(miss) == 0:
            st.success("No missing values detected.")
        else:
            miss_df = miss.reset_index()
            miss_df.columns = ["Column", "Missing Count"]
            miss_df["Missing %"] = (miss_df["Missing Count"] / len(raw_df) * 100).round(2)
            st.dataframe(miss_df.head(50), use_container_width=True)

            fig = px.bar(
                miss_df.head(30), x="Column", y="Missing %",
                title="Top 30 Columns by Missing Value %",
                color="Missing %", color_continuous_scale="Reds",
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

    with tab_types:
        dtype_df = pd.DataFrame({
            "Column": list(s["dtypes"].keys()),
            "Dtype" : list(s["dtypes"].values()),
        })
        type_counts = dtype_df["Dtype"].value_counts().reset_index()
        type_counts.columns = ["Dtype", "Count"]
        col_a, col_b = st.columns([1, 2])
        col_a.dataframe(type_counts, use_container_width=True)
        fig2 = px.pie(type_counts, names="Dtype", values="Count", title="Column Data Types")
        col_b.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("### Cleaning Report")
    cr = pr["clean_report"]
    cr_df = pd.DataFrame(list(cr.items()), columns=["Step", "Value"])
    st.dataframe(cr_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 – EDA
# ════════════════════════════════════════════════════════════════════════════

with TAB_EDA:
    st.markdown('<div class="section-hdr">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    if not pipeline_ok:
        st.error(pipeline_err)
        st.stop()

    cleaned_df = pr["cleaned_df"]
    X_eda      = pr["X"]
    y_eda      = pr["y"]

    # ── Class distribution ────────────────────────────────────────────────
    st.markdown("#### Class Distribution")
    class_df = y_eda.value_counts().reset_index()
    class_df.columns = ["Label", "Count"]
    class_df["Class"] = class_df["Label"].map({1: "PASS (1)", -1: "FAIL (-1)"})
    class_df["Percentage"] = (class_df["Count"] / len(y_eda) * 100).round(2)

    col1, col2 = st.columns(2)
    fig_cls = px.bar(
        class_df, x="Class", y="Count",
        text="Count", color="Class",
        color_discrete_map={"PASS (1)": "#2ecc71", "FAIL (-1)": "#e74c3c"},
        title="Class Distribution (Raw)",
    )
    fig_cls.update_traces(textposition="outside")
    col1.plotly_chart(fig_cls, use_container_width=True)

    fig_pie = px.pie(
        class_df, names="Class", values="Count",
        color="Class",
        color_discrete_map={"PASS (1)": "#2ecc71", "FAIL (-1)": "#e74c3c"},
        title="Class Balance",
    )
    col2.plotly_chart(fig_pie, use_container_width=True)

    st.info(f"⚠️ Class imbalance ratio:  **1 PASS : {pr['stats'].get('imbalance_ratio','?')} FAIL**  "
            f"— addressed during training using **SMOTE** oversampling.")

    # ── Signal distributions ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Signal Feature Distributions")
    num_feat_cols = [c for c in X_eda.select_dtypes(include=[np.number]).columns
                     if c not in [TIME_COL]][:50]

    sel_feature = st.selectbox(
        "Select a signal feature to visualise", num_feat_cols, index=0
    )

    col_a, col_b = st.columns(2)
    fig_hist = px.histogram(
        cleaned_df, x=sel_feature, color=cleaned_df[TARGET_COL].map({1:"PASS",-1:"FAIL"}),
        nbins=50, barmode="overlay", opacity=0.7,
        color_discrete_map={"PASS":"#2ecc71","FAIL":"#e74c3c"},
        title=f"Distribution of {sel_feature} by Class",
        labels={"color":"Class"},
    )
    col_a.plotly_chart(fig_hist, use_container_width=True)

    fig_box = px.box(
        cleaned_df, x=cleaned_df[TARGET_COL].map({1:"PASS",-1:"FAIL"}),
        y=sel_feature,
        color=cleaned_df[TARGET_COL].map({1:"PASS",-1:"FAIL"}),
        color_discrete_map={"PASS":"#2ecc71","FAIL":"#e74c3c"},
        title=f"Box Plot: {sel_feature}",
        labels={"x":"Class"},
    )
    col_b.plotly_chart(fig_box, use_container_width=True)

    # ── Correlation with target ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Top Features Correlated with Target")
    top_corr = compute_top_correlations(X_eda, y_eda, top_n=25)
    fig_corr = px.bar(
        top_corr, x="abs_corr_with_target", y="feature",
        orientation="h", color="abs_corr_with_target",
        color_continuous_scale="Blues",
        title="Top 25 Features by |Pearson Correlation| with Pass/Fail",
    )
    fig_corr.update_layout(yaxis=dict(autorange="reversed"), height=550)
    st.plotly_chart(fig_corr, use_container_width=True)

    # ── PCA 2-D scatter ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### PCA 2-D Visualisation")

    if st.session_state["feature_result"] is not None:
        fp = st.session_state["feature_result"]
        pca_2d = fp.get("X_train_pca_2d")
        y_tr   = st.session_state.get("y_train_cached")
        if pca_2d is not None and y_tr is not None:
            pca_df = pca_2d.copy()
            pca_df["Class"] = y_tr.values[:len(pca_df)]
            pca_df["Class"] = pca_df["Class"].map({1:"PASS",-1:"FAIL"})
            fig_pca = px.scatter(
                pca_df, x="PC1", y="PC2", color="Class",
                color_discrete_map={"PASS":"#2ecc71","FAIL":"#e74c3c"},
                opacity=0.6, title="PCA 2-D — Training Data",
                labels={"PC1":f"PC1 ({fp['pca_2d_evr'][0]*100:.1f}% var)",
                        "PC2":f"PC2 ({fp['pca_2d_evr'][1]*100:.1f}% var)"},
            )
            st.plotly_chart(fig_pca, use_container_width=True)
        else:
            st.info("Train the model first to see the PCA scatter plot.")
    else:
        st.info("Train the model (tab 🤖 Model Training) to unlock the PCA 2-D plot.")

    # ── Time features ─────────────────────────────────────────────────────
    time_cols_present = [c for c in ["time_hour","time_month","time_day_of_week","time_day"]
                         if c in cleaned_df.columns]
    if time_cols_present:
        st.markdown("---")
        st.markdown("#### Time Feature Distributions")
        t_col = st.selectbox("Select time feature", time_cols_present)
        fig_t = px.histogram(
            cleaned_df, x=t_col,
            color=cleaned_df[TARGET_COL].map({1:"PASS",-1:"FAIL"}),
            barmode="group", nbins=24,
            color_discrete_map={"PASS":"#2ecc71","FAIL":"#e74c3c"},
            title=f"{t_col} distribution by Class",
        )
        st.plotly_chart(fig_t, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 – FEATURE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════

with TAB_FEAT:
    st.markdown('<div class="section-hdr">🔬 Feature Analysis</div>', unsafe_allow_html=True)

    fp_result = st.session_state["feature_result"]

    if fp_result is None:
        st.info("Train the model first (tab 🤖 Model Training) to see feature analysis.")
    else:
        rep = fp_result["report"]
        col1, col2, col3 = st.columns(3)
        col1.metric("After Variance Filter",
                    rep["after_variance_threshold"]["kept"],
                    delta=f"-{rep['after_variance_threshold']['removed']} removed")
        col2.metric("After Correlation Pruning",
                    rep["after_correlation_pruning"]["kept"],
                    delta=f"-{rep['after_correlation_pruning']['removed']} removed")
        col3.metric("After SelectKBest",
                    rep["after_kbest"]["kept"])

        # ── F-scores ──────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### Univariate F-Scores (SelectKBest)")
        scores_df = fp_result["scores_df"]
        top_n_feat = st.slider("Show top N features", 10, 80, 30)
        fig_fscore = px.bar(
            scores_df.head(top_n_feat), x="f_score", y="feature",
            orientation="h",
            color="selected",
            color_discrete_map={True:"#1e3a5f", False:"#aaa"},
            title=f"Top {top_n_feat} Features by ANOVA F-Score",
        )
        fig_fscore.update_layout(yaxis=dict(autorange="reversed"), height=600)
        st.plotly_chart(fig_fscore, use_container_width=True)

        # ── Feature importance (from best model) ─────────────────────────
        if st.session_state["training_result"] is not None:
            tr = st.session_state["training_result"]
            best_model = tr["best_model"]
            feat_names = fp_result["feature_names"]

            fi_df = get_feature_importance(best_model, feat_names, top_n=25)
            if fi_df is not None:
                st.markdown("---")
                st.markdown(f"#### Feature Importances — {tr['best_model_name']}")
                fig_fi = px.bar(
                    fi_df, x="importance", y="feature",
                    orientation="h", color="importance",
                    color_continuous_scale="Viridis",
                    title=f"Top 25 Feature Importances ({tr['best_model_name']})",
                )
                fig_fi.update_layout(yaxis=dict(autorange="reversed"), height=550)
                st.plotly_chart(fig_fi, use_container_width=True)

        # ── Pipeline summary table ────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### Feature Pipeline Summary")
        pipe_items = []
        for stage, info in [
            ("Variance Threshold",  rep["after_variance_threshold"]),
            ("Correlation Pruning", rep["after_correlation_pruning"]),
            ("SelectKBest",         rep["after_kbest"]),
        ]:
            pipe_items.append({"Stage": stage, **info})
        st.dataframe(pd.DataFrame(pipe_items), use_container_width=True)

        st.markdown("---")
        st.markdown("#### Final Selected Feature Names")
        feat_df = pd.DataFrame({"Feature": fp_result["feature_names"]})
        st.dataframe(feat_df, use_container_width=True, height=300)


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 – MODEL TRAINING
# ════════════════════════════════════════════════════════════════════════════

with TAB_TRAIN:
    st.markdown('<div class="section-hdr">🤖 Model Training</div>', unsafe_allow_html=True)

    if not pipeline_ok:
        st.error(pipeline_err)
        st.stop()

    st.markdown("Configure training in the sidebar, then click **Train Models**.")

    col_a, col_b, col_c = st.columns(3)
    col_a.info(f"Top-K features : **{st.session_state['k_best']}**")
    col_b.info(f"Test split     : **{int(st.session_state['test_size']*100)}%**")
    col_c.info(f"Cross-Val      : **{'Yes' if st.session_state['run_cv'] else 'No'}**")

    train_btn = st.button("🚀 Train All Models", type="primary", use_container_width=True)

    if train_btn:
        try:
            pr_local = st.session_state["pipeline_result"]
            if pr_local is None:
                st.error("❌ Dataset not loaded. Upload signal-data.csv via the sidebar first.")
                st.stop()

            X_all = pr_local["X"]
            y_all = pr_local["y"]

            st.info(f"Dataset loaded: {X_all.shape[0]} rows × {X_all.shape[1]} features  |  "
                    f"Classes: {sorted(y_all.unique().tolist())}")

            with st.spinner("Step 1/3 — Splitting data & engineering features…"):
                X_train, X_test, y_train, y_test = train_test_split(
                    X_all, y_all,
                    test_size    = st.session_state["test_size"],
                    random_state = 42,
                    stratify     = y_all,
                )
                st.session_state["y_train_cached"] = y_train

                fp = run_feature_pipeline(
                    X_train, y_train, X_test,
                    k_best       = st.session_state["k_best"],
                    scale_method = "robust",
                    verbose      = False,
                )
                st.session_state["feature_result"] = fp
            st.success(f"✅ Feature engineering done — {fp['X_train_final'].shape[1]} features selected.")

            # Training
            progress_bar = st.progress(0)
            status_text  = st.empty()

            def progress_cb(name, idx, total):
                progress_bar.progress(idx / total)
                status_text.text(f"Training: {name}  ({idx}/{total})")

            with st.spinner("Step 2/3 — Training models…"):
                comp = train_and_compare_all(
                    fp["X_train_final"], y_train,
                    fp["X_test_final"],  y_test,
                    apply_smote_flag  = True,
                    run_cv            = st.session_state["run_cv"],
                    cv_folds          = 5,
                    progress_callback = progress_cb,
                )
            progress_bar.progress(1.0)
            status_text.empty()
            st.session_state["training_result"] = comp

            with st.spinner("Step 3/3 — Saving model…"):
                roc_data = get_roc_curve_data(
                    comp["trained_models"], fp["X_test_final"], y_test
                )
                st.session_state["roc_data"] = roc_data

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
                save_artefact(bundle)
                st.session_state["bundle"] = bundle

            st.success(
                f"✅ Training complete!  Best model: **{comp['best_model_name']}**  |  "
                f"ROC-AUC: **{comp['best_metrics'].get('roc_auc')}**  |  "
                f"MCC: **{comp['best_metrics'].get('mcc')}**"
            )
            st.balloons()

        except Exception as _train_err:
            import traceback
            st.error(f"❌ Training failed: {_train_err}")
            st.code(traceback.format_exc(), language="python")

    # ── SMOTE Report ──────────────────────────────────────────────────────
    tr = st.session_state["training_result"]
    if tr is not None:
        sr = tr.get("smote_report", {})
        if sr:
            st.markdown("---")
            st.markdown("#### SMOTE Oversampling Report")
            s_col1, s_col2 = st.columns(2)

            before = sr.get("before_counts", {})
            after  = sr.get("after_counts",  {})

            before_df = pd.DataFrame({
                "Class":["PASS (1)","FAIL (-1)"],
                "Count":[before.get("1",before.get("1.0",0)),
                         before.get("-1",before.get("-1.0",0))],
                "Stage":["Before SMOTE","Before SMOTE"],
            })
            after_df = pd.DataFrame({
                "Class":["PASS (1)","FAIL (-1)"],
                "Count":[after.get("1",after.get("1.0",0)),
                         after.get("-1",after.get("-1.0",0))],
                "Stage":["After SMOTE","After SMOTE"],
            })
            smote_plot_df = pd.concat([before_df, after_df])
            fig_smote = px.bar(
                smote_plot_df, x="Class", y="Count",
                color="Stage", barmode="group",
                title="Class Distribution Before vs After SMOTE",
                color_discrete_map={"Before SMOTE":"#e74c3c","After SMOTE":"#2ecc71"},
            )
            s_col1.plotly_chart(fig_smote, use_container_width=True)

            s_col2.markdown("**SMOTE Details**")
            s_col2.write(f"- Method: **{sr.get('method','SMOTE')}**")
            s_col2.write(f"- k-neighbours: **{sr.get('k_neighbors','?')}**")
            s_col2.write(f"- Synthetic samples added: **{sr.get('samples_added','?')}**")
            s_col2.write(f"- Before: PASS={before.get('1','?')}, FAIL={before.get('-1','?')}")
            after_pass = after.get("1", after.get("1.0","?"))
            after_fail = after.get("-1", after.get("-1.0","?"))
            s_col2.write(f"- After:  PASS={after_pass}, FAIL={after_fail}")


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 – MODEL COMPARISON
# ════════════════════════════════════════════════════════════════════════════

with TAB_COMPARE:
    st.markdown('<div class="section-hdr">📈 Model Comparison & Evaluation</div>',
                unsafe_allow_html=True)

    tr = st.session_state["training_result"]

    if tr is None:
        st.info("Train the models first (tab 🤖 Model Training).")
    else:
        comp_df = tr["comparison_df"]

        # ── Headline metric table ─────────────────────────────────────────
        st.markdown("#### Model Performance Summary")
        display_cols = [c for c in [
            "model_name","accuracy","f1_macro","f1_pass","recall_pass",
            "precision_pass","roc_auc","mcc","train_time_sec",
            "cv_f1_mean","cv_auc_mean",
        ] if c in comp_df.columns]

        styled = comp_df[display_cols].copy()
        styled = styled.rename(columns={
            "model_name"    : "Model",
            "accuracy"      : "Accuracy",
            "f1_macro"      : "F1 Macro",
            "f1_pass"       : "F1 PASS",
            "recall_pass"   : "Recall PASS",
            "precision_pass": "Prec. PASS",
            "roc_auc"       : "ROC-AUC",
            "mcc"           : "MCC",
            "train_time_sec": "Train(s)",
            "cv_f1_mean"    : "CV F1",
            "cv_auc_mean"   : "CV AUC",
        })
        st.dataframe(styled.style.highlight_max(
            subset=["F1 Macro","ROC-AUC","MCC","F1 PASS"],
            color="#d4edda"
        ), use_container_width=True)

        st.markdown(f"**Best model selected: {tr['best_model_name']}** (highest ROC-AUC)")

        # ── Bar chart comparison ──────────────────────────────────────────
        st.markdown("---")
        metric_choice = st.selectbox(
            "Compare models by metric",
            ["roc_auc","f1_macro","f1_pass","mcc","accuracy","recall_pass"],
            index=0,
        )
        fig_bar = px.bar(
            comp_df.sort_values(metric_choice, ascending=False),
            x="model_name", y=metric_choice,
            text=metric_choice, color="model_name",
            title=f"Model Comparison — {metric_choice.upper()}",
        )
        fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_bar.update_layout(showlegend=False, xaxis_title="Model", yaxis_title=metric_choice)
        st.plotly_chart(fig_bar, use_container_width=True)

        # ── ROC curves ────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### ROC Curves")
        roc_data = st.session_state["roc_data"]
        if roc_data:
            fig_roc = go.Figure()
            fig_roc.add_shape(type="line", x0=0, x1=1, y0=0, y1=1,
                              line=dict(dash="dash", color="grey"))
            for mname, rdata in roc_data.items():
                fig_roc.add_trace(go.Scatter(
                    x=rdata["fpr"], y=rdata["tpr"],
                    mode="lines",
                    name=f"{mname}  (AUC={rdata['auc']:.3f})",
                ))
            fig_roc.update_layout(
                title="ROC Curves — All Models",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                legend_title="Model",
                height=500,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        # ── Confusion matrices ─────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### Confusion Matrices")
        results = tr["results"]

        ncols = 3
        cm_chunks = [results[i:i+ncols] for i in range(0, len(results), ncols)]

        for chunk in cm_chunks:
            cols = st.columns(ncols)
            for col, res in zip(cols, chunk):
                cm = res.get("confusion_matrix")
                if cm:
                    cm_arr = np.array(cm)
                    # labels: FAIL(-1) = index 0, PASS(1) = index 1
                    fig_cm = px.imshow(
                        cm_arr,
                        text_auto=True,
                        x=["Pred FAIL","Pred PASS"],
                        y=["True FAIL","True PASS"],
                        color_continuous_scale="Blues",
                        title=res["model_name"],
                    )
                    fig_cm.update_layout(height=280, margin=dict(t=40,b=10,l=10,r=10))
                    col.plotly_chart(fig_cm, use_container_width=True)

        # ── Best model detailed report ─────────────────────────────────────
        st.markdown("---")
        st.markdown(f"#### Detailed Classification Report — {tr['best_model_name']}")
        best_m = tr["best_metrics"]
        st.code(best_m.get("classification_report","N/A"), language=None)

        # ── Radar chart ────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### Multi-Metric Radar Chart")
        radar_metrics = ["accuracy","f1_macro","f1_pass","recall_pass","roc_auc","mcc"]
        radar_cols    = [c for c in radar_metrics if c in comp_df.columns]

        fig_radar = go.Figure()
        for _, row in comp_df.iterrows():
            vals = [float(row[c]) if pd.notna(row[c]) else 0 for c in radar_cols]
            vals += [vals[0]]   # close polygon
            theta = radar_cols + [radar_cols[0]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals, theta=theta,
                fill="toself", name=row["model_name"], opacity=0.6,
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,1])),
            title="Model Radar Chart — Key Metrics",
            height=500,
        )
        st.plotly_chart(fig_radar, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 7 – PREDICT
# ════════════════════════════════════════════════════════════════════════════

with TAB_PREDICT:
    st.markdown('<div class="section-hdr">🔮 Prediction Engine</div>', unsafe_allow_html=True)

    # ── Load bundle ────────────────────────────────────────────────────────
    bundle = st.session_state.get("bundle")
    if bundle is None and artefact_exists():
        try:
            bundle = load_artefact()
            st.session_state["bundle"] = bundle
        except Exception as e:
            st.error(f"Could not load saved model: {e}")

    if bundle is None:
        st.warning("No trained model available. Please train the model first (tab 🤖 Model Training).")
        st.stop()

    meta = load_metadata() or {}
    st.success(
        f"✅ Model ready: **{bundle['model_name']}**  |  "
        f"ROC-AUC: **{meta.get('test_roc_auc','?')}**  |  "
        f"MCC: **{meta.get('test_mcc','?')}**"
    )

    pred_mode = st.radio(
        "Prediction mode",
        ["📁 Batch CSV Upload", "✏️ Manual Feature Entry"],
        horizontal=True,
    )

    # ── BATCH UPLOAD ──────────────────────────────────────────────────────
    if pred_mode == "📁 Batch CSV Upload":
        st.markdown("Upload a CSV file with the same signal columns as the training data.")
        pred_file = st.file_uploader("Upload CSV for prediction", type=["csv"], key="pred_upload")

        if pred_file:
            import io
            pred_df = pd.read_csv(io.BytesIO(pred_file.read()), low_memory=False)
            st.markdown(f"Loaded **{len(pred_df):,} rows**, **{len(pred_df.columns)} columns**.")
            st.dataframe(pred_df.head(5), use_container_width=True)

            if st.button("▶ Run Prediction", type="primary"):
                with st.spinner("Predicting…"):
                    results_df = predict_dataframe(pred_df, bundle)
                    append_to_history(results_df, source="batch_upload")
                    st.session_state["pred_results"] = results_df

        if st.session_state["pred_results"] is not None:
            res_df = st.session_state["pred_results"]
            st.markdown("---")
            st.markdown("#### Prediction Results")

            pass_n = (res_df["prediction_label"] == "PASS").sum()
            fail_n = (res_df["prediction_label"] == "FAIL").sum()
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Predicted",  len(res_df))
            col2.metric("PASS predictions", pass_n, delta=f"{pass_n/len(res_df)*100:.1f}%")
            col3.metric("FAIL predictions", fail_n, delta=f"{fail_n/len(res_df)*100:.1f}%")

            # Result distribution
            res_chart = res_df["prediction_label"].value_counts().reset_index()
            res_chart.columns = ["Label","Count"]
            fig_res = px.bar(
                res_chart, x="Label", y="Count",
                color="Label", text="Count",
                color_discrete_map={"PASS":"#2ecc71","FAIL":"#e74c3c"},
                title="Prediction Distribution",
            )
            fig_res.update_traces(textposition="outside")
            st.plotly_chart(fig_res, use_container_width=True)

            # Confidence distribution
            fig_conf = px.histogram(
                res_df, x="confidence",
                color="prediction_label",
                nbins=30, barmode="overlay", opacity=0.75,
                color_discrete_map={"PASS":"#2ecc71","FAIL":"#e74c3c"},
                title="Prediction Confidence Distribution",
            )
            st.plotly_chart(fig_conf, use_container_width=True)

            st.dataframe(res_df, use_container_width=True)

            csv_bytes = results_to_csv_bytes(res_df)
            st.download_button(
                "⬇ Download Results CSV",
                data=csv_bytes,
                file_name="predictions.csv",
                mime="text/csv",
            )

    # ── MANUAL ENTRY ──────────────────────────────────────────────────────
    else:
        st.markdown("Enter values for key signal features manually.")
        feature_names = bundle["feature_names"]
        top_features  = feature_names[:20]   # show first 20

        st.info(f"The trained model uses **{len(feature_names)} features**. "
                f"Enter values for up to 20 below; the rest default to 0.")

        input_vals = {}
        cols_per_row = 4
        rows = [top_features[i:i+cols_per_row] for i in range(0, len(top_features), cols_per_row)]

        for row_feats in rows:
            row_cols = st.columns(cols_per_row)
            for col, feat in zip(row_cols, row_feats):
                input_vals[feat] = col.number_input(
                    feat, value=0.0, format="%.4f", key=f"manual_{feat}"
                )

        if st.button("▶ Predict Single Record", type="primary"):
            with st.spinner("Predicting…"):
                single_result = predict_single(input_vals, bundle)
                append_to_history(
                    pd.DataFrame([{
                        "row_index": 0,
                        "prediction_label"  : single_result["label"],
                        "prediction_numeric": single_result["numeric"],
                        "pass_probability"  : single_result["pass_prob"],
                        "fail_probability"  : single_result["fail_prob"],
                        "confidence"        : single_result["confidence"],
                        "predicted_at"      : __import__("datetime").datetime.now().isoformat(),
                    }]),
                    source="manual",
                )

            label   = single_result["label"]
            conf    = single_result["confidence"]
            p_pass  = single_result["pass_prob"]
            p_fail  = single_result["fail_prob"]

            st.markdown("---")
            st.markdown("### Prediction Result")
            badge_cls = "pass-badge" if label == "PASS" else "fail-badge"
            st.markdown(
                f'<div class="{badge_cls}" style="font-size:2rem;display:inline-block">'
                f'{"✅" if label=="PASS" else "❌"}  {label}'
                f'</div>',
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Prediction",     label)
            m2.metric("Confidence",     f"{conf*100:.1f}%")
            m3.metric("PASS / FAIL prob", f"{p_pass:.3f} / {p_fail:.3f}")

            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=p_pass * 100,
                title={"text": "P(PASS) %"},
                gauge={
                    "axis":  {"range": [0, 100]},
                    "bar":   {"color": "#2ecc71" if label=="PASS" else "#e74c3c"},
                    "steps": [
                        {"range": [0,  40], "color": "#fde8e8"},
                        {"range": [40, 60], "color": "#fef9e7"},
                        {"range": [60,100], "color": "#e8fdf2"},
                    ],
                    "threshold": {
                        "line": {"color":"#1e3a5f","width":4},
                        "thickness":0.75, "value":50,
                    },
                },
                number={"suffix":"%"},
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)

            st.markdown(
                f"**Interpretation:** The model predicts this signal record is **{label}** "
                f"with a confidence of **{conf*100:.1f}%**. "
                f"Probability of PASS = {p_pass:.4f}, probability of FAIL = {p_fail:.4f}."
            )


# ════════════════════════════════════════════════════════════════════════════
# TAB 8 – PREDICTION HISTORY
# ════════════════════════════════════════════════════════════════════════════

with TAB_HISTORY:
    st.markdown('<div class="section-hdr">📜 Prediction History</div>', unsafe_allow_html=True)

    hist = load_history()

    if hist is None or len(hist) == 0:
        st.info("No predictions made yet. Use the 🔮 Predict tab to generate predictions.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Predictions", len(hist))
        col2.metric("PASS", (hist["prediction_label"] == "PASS").sum())
        col3.metric("FAIL", (hist["prediction_label"] == "FAIL").sum())

        # Filter by source
        sources = hist.get("source", pd.Series()).unique().tolist() if "source" in hist.columns else []
        if sources:
            selected_src = st.multiselect("Filter by source", sources, default=sources)
            hist_view = hist[hist["source"].isin(selected_src)]
        else:
            hist_view = hist

        # Trend chart
        if "predicted_at" in hist_view.columns:
            hist_view = hist_view.copy()
            hist_view["predicted_at"] = pd.to_datetime(hist_view["predicted_at"], errors="coerce")
            hist_view = hist_view.sort_values("predicted_at")
            fig_trend = px.scatter(
                hist_view, x="predicted_at", y="confidence",
                color="prediction_label",
                color_discrete_map={"PASS":"#2ecc71","FAIL":"#e74c3c"},
                title="Prediction Confidence Over Time",
                labels={"predicted_at":"Time","confidence":"Confidence"},
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        st.dataframe(hist_view, use_container_width=True)

        dl_col, clr_col = st.columns(2)
        dl_bytes = history_to_csv_bytes()
        if dl_bytes:
            dl_col.download_button(
                "⬇ Download Full History CSV",
                data=dl_bytes,
                file_name="prediction_history.csv",
                mime="text/csv",
            )

        if clr_col.button("🗑 Clear History", type="secondary"):
            clear_history()
            st.success("History cleared.")
            st.rerun()


# ════════════════════════════════════════════════════════════════════════════
# TAB 9 – DOCUMENTATION
# ════════════════════════════════════════════════════════════════════════════

with TAB_DOCS:
    st.markdown('<div class="section-hdr">📚 Project Documentation</div>', unsafe_allow_html=True)

    st.markdown("""
## Signal Pass/Fail Prediction System — Technical Documentation

### 1. Problem Statement
Industrial manufacturing processes generate hundreds of signal measurements per
production unit. The goal is to predict whether a unit **PASS**es or **FAIL**s
quality control based on these signals, enabling early fault detection and
reducing inspection costs.

---

### 2. Dataset
| Property | Value |
|---|---|
| File | `signal-data.csv` |
| Records | 1,567 |
| Feature columns | ~590 (signals 0–589) |
| Target column | `Pass/Fail` (1=PASS, −1=FAIL) |
| PASS records | ~104 |
| FAIL records | ~1,463 |
| Imbalance ratio | ~1:14 |
| Contains missing values | Yes |

---

### 3. Data Preprocessing Pipeline

#### 3.1 Cleaning
1. **Target coercion** – target cast to int {1, −1}; rows with invalid target dropped.
2. **Duplicate removal** – exact duplicate rows removed.
3. **Infinite value replacement** – `±inf` replaced with `NaN`.
4. **High-missing columns** – columns with >95% missing values dropped.
5. **Imputation** – remaining NaN filled with column median (numeric) or mode (categorical).
6. **Constant feature removal** – zero-variance columns dropped.

#### 3.2 Time Feature Engineering
The `Time` column is parsed and the following features extracted:
- `time_hour`, `time_day_of_week`, `time_month`, `time_day`

**Year is excluded**: year is near-constant within a production run and
would not generalise; including it risks the model learning temporal artefacts
rather than signal patterns.

**Leakage note**: time features describe *when* a sample was collected, not
whether it passed. They are created before the train/test split but carry no
future-target information, so their inclusion is safe.

---

### 4. Feature Engineering

| Stage | Method | Purpose |
|---|---|---|
| 1 | Variance Threshold (0.01) | Remove near-constant signals |
| 2 | Correlation Pruning (|r| > 0.95) | Remove redundant signals |
| 3 | SelectKBest (F-statistic) | Keep top-K most discriminative features |
| 4 | RobustScaler | Normalise, robust to outliers |

**Why RobustScaler?** Industrial signal data frequently contains sensor-spike
outliers. RobustScaler uses median / IQR instead of mean / std, making it more
resistant to these outliers than StandardScaler.

---

### 5. Class Imbalance Handling

The dataset contains ~14× more FAIL than PASS records.

**Method chosen: SMOTE (Synthetic Minority Over-sampling Technique)**

- Generates synthetic PASS samples by interpolating between existing minority
  class neighbours in feature space.
- Applied **only to the training split** — test data is never touched by
  SMOTE to ensure unbiased evaluation.
- Combined with `class_weight='balanced'` in applicable models.

**Why not simple duplication?** Random oversampling simply copies existing
samples, risking overfitting. SMOTE creates diverse synthetic samples, helping
the model learn a better decision boundary.

---

### 6. Models Trained

| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline, interpretable |
| Random Forest | Ensemble, robust, feature importances |
| Gradient Boosting | Sklearn sequential boosting |
| SVM (RBF) | Effective in high-dimensional feature spaces |
| XGBoost | High-performance gradient boosting |
| LightGBM | Fast, memory-efficient, strong on imbalanced data |

All models use `class_weight='balanced'` where the parameter is available.

---

### 7. Evaluation Metrics

| Metric | Why chosen |
|---|---|
| **ROC-AUC** | Threshold-independent; primary selection metric |
| **MCC** | Single balanced metric for binary imbalanced classification |
| **F1 Macro** | Balances precision and recall across both classes |
| **F1 PASS** | Specifically measures performance on the minority class |
| **Recall PASS** | Fraction of true PASS records correctly identified |
| Confusion Matrix | Detailed TP/TN/FP/FN breakdown |

Accuracy alone is **not** used as the primary metric because a trivial model
that always predicts FAIL would achieve ~93% accuracy while being useless.

---

### 8. Model Persistence

The best model and its complete preprocessing pipeline (selectors + scaler)
are saved to `models/model_bundle.joblib` using joblib.

A human-readable sidecar `models/model_metadata.json` is also written.

At prediction time the bundle is loaded from disk — **no retraining required**.
Incoming data is transformed through the identical pipeline that was fitted on
training data.

---

### 9. Project Structure

```
corizo/
├── app.py                    ← Streamlit dashboard (this file)
├── requirements.txt
├── signal-data.csv           ← Place dataset here
├── src/
│   ├── data_pipeline.py      ← Ingestion, cleaning, time features
│   ├── feature_engineering.py← VT, correlation, KBest, scaling, PCA
│   ├── ml_training.py        ← SMOTE, model training, evaluation
│   └── predictor.py          ← Save/load, predict, history
├── models/
│   ├── model_bundle.joblib   ← Saved artefact (auto-created)
│   └── model_metadata.json   ← Sidecar metadata
├── reports/
│   └── prediction_history.csv← Prediction log (auto-created)
└── data/                     ← Alternative CSV location
```

---

### 10. How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Place signal-data.csv in the project root, then:
streamlit run app.py
```

---

### 11. References

- Chawla et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR.
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR.
- Chen & Guestrin (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
- Ke et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- Matthews (1975). *Comparison of the predicted and observed secondary structure of T4 phage lysozyme.* Biochimica et Biophysica Acta.
""")
