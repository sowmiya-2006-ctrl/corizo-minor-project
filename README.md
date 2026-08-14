# ⚡ Signal Pass/Fail Prediction System
### Final-Year Capstone Project — Industrial Signal Quality Classification

---

## Quick Start

### Step 1 — Install Python
Download and install **Python 3.10 or 3.11** from https://www.python.org/downloads/  
☑ Tick **"Add Python to PATH"** during installation.

### Step 2 — Place the Dataset
Copy `signal-data.csv` into the project root folder:
```
corizo/
└── signal-data.csv   ← place it here
```

### Step 3 — Run (Windows)

**Option A — PowerShell (recommended)**
```powershell
# Right-click setup_and_run.ps1 → "Run with PowerShell"
# Or from a terminal:
cd "C:\Users\Sowmiya\OneDrive\Desktop\corizo"
powershell -ExecutionPolicy Bypass -File setup_and_run.ps1
```

**Option B — Command Prompt**
```bat
cd "C:\Users\Sowmiya\OneDrive\Desktop\corizo"
setup.bat          # first time only — creates venv, installs deps
run_app.bat        # every subsequent run
```

**Option C — Manual**
```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## Project Structure

```
corizo/
├── app.py                      ← Streamlit dashboard (main entry point)
├── requirements.txt            ← All Python dependencies
├── setup.bat                   ← Windows setup script
├── run_app.bat                 ← Windows launch script
├── setup_and_run.ps1           ← PowerShell one-click setup + launch
├── signal-data.csv             ← Place dataset here
│
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py        ← Data ingestion, cleaning, time features
│   ├── feature_engineering.py  ← VT, correlation pruning, KBest, PCA, scaling
│   ├── ml_training.py          ← SMOTE, model training, evaluation, comparison
│   └── predictor.py            ← Model persistence, prediction engine, history
│
├── models/
│   ├── model_bundle.joblib     ← Auto-created after training
│   └── model_metadata.json     ← Human-readable model summary
│
├── reports/
│   └── prediction_history.csv  ← Auto-created prediction log
│
├── data/                       ← Alternative CSV location
└── assets/
```

---

## Dataset

| Property | Value |
|---|---|
| File | `signal-data.csv` |
| Records | 1,567 |
| Features | ~590 signal columns (0–589) |
| Target | `Pass/Fail` — 1=PASS, −1=FAIL |
| PASS count | ~104 |
| FAIL count | ~1,463 |
| Imbalance ratio | ~1:14 |
| Missing values | Yes |

---

## Dashboard Tabs

| Tab | Description |
|---|---|
| 🏠 Overview | Project summary, dataset status, workflow |
| 📂 Data Explorer | Raw preview, stats, missing values, types |
| 📊 EDA | Class balance, signal distributions, correlations, PCA |
| 🔬 Feature Analysis | F-scores, importances, pipeline summary |
| 🤖 Model Training | Train all 6 models with SMOTE, progress bar |
| 📈 Model Comparison | Metrics table, ROC curves, confusion matrices, radar chart |
| 🔮 Predict | Batch CSV upload or manual feature entry |
| 📜 History | Prediction log, trend chart, download |
| 📚 Documentation | Full methodology and technical notes |

---

## ML Pipeline Summary

1. **Data Cleaning** — dedup, inf→NaN, median imputation, constant col drop  
2. **Time Features** — hour, day-of-week, month, day (year excluded)  
3. **Variance Threshold** — removes near-zero variance signals  
4. **Correlation Pruning** — removes redundant correlated pairs (|r| > 0.95)  
5. **SelectKBest** — keeps top-K features by ANOVA F-statistic  
6. **RobustScaler** — outlier-resistant feature normalisation  
7. **SMOTE** — synthetic oversampling of PASS class (training data only)  
8. **6 Models trained** — LR, Random Forest, Gradient Boosting, SVM, XGBoost, LightGBM  
9. **Best model selected** by ROC-AUC  
10. **Model saved** to disk — no retraining required for predictions  

---

## Dependencies

```
streamlit        1.35.0
pandas           2.1.4
numpy            1.26.4
scikit-learn     1.4.2
imbalanced-learn 0.12.3
plotly           5.22.0
joblib           1.4.2
xgboost          2.0.3
lightgbm         4.3.0
scipy            1.13.0
```
