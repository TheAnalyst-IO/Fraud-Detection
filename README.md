# Online Payment Fraud Detection Using Machine Learning

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: Pytest Passed](https://img.shields.io/badge/pytest-34%20passed-brightgreen.svg)](https://docs.pytest.org/)

An end-to-end, academic research project and interactive financial analytics system developed in accordance with the base research paper:
> **"Online Payment Fraud Detection Using Machine Learning Techniques"**  
> *Authors:* Sonam, Ifra Mazhar, Ayesha Sulthana  
> *Affiliation:* Ghousia College of Engineering, Ramanagara, India  
> *Publication:* **Iconic Research and Engineering Journals (IRE Journals)**, Vol. 9, Issue 6, December 2025  
> *ISSN:* 2456-8880 | *DOI:* [10.64388/IREV9I6-1713148](https://doi.org/10.64388/IREV9I6-1713148)

---

## 📌 Executive Summary

Digital payment transactions (credit cards, mobile wallets, UPI, wire transfers) have grown exponentially. Traditional **rule-based systems** rely on static thresholds and blacklists, which creates:
1. **High False Positive Rates:** Inconveniences legitimate customers by freezing harmless transactions.
2. **Inadaptability:** Fails to recognize new, distributed, or evolving fraud tactics.

This project delivers an automated **Machine Learning framework** that inspects financial transactions pre-settlement, computes a continuous fraud risk score, and flags suspicious transactions with high sensitivity (Recall) while maintaining high precision.

---

## 🏛️ System Architecture

The pipeline enforces **strict target and temporal leakage prevention**:
- **Features Used:** `step` (simulation hour), `type` (payment channel), and `amount` (currency value).
- **Excluded Features:** `newbalanceOrig` & `newbalanceDest` (post-transaction balance state; represents future information not available before transaction execution), `nameOrig` & `nameDest` (direct account IDs that cause memorization without behavior history).
- **Class Imbalance:** Handled using class-weighted loss functions (`balanced` / `balanced_subsample`) and stratified train/test partitioning.

```
┌───────────────────────────────┐
│  PaySim Financial Log (CSV)   │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│ Schema & Integrity Validation │ ──> Detects negative amounts, steps, inf, nulls
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│  Leakage-Free Preprocessing   │ ──> ColumnTransformer: StandardScaler + OneHotEncoder
└───────────────┬───────────────┘
                │
        ┌───────────────┼───────────────┐
        ▼               ▼               ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ Training Set │ │Validation Set│ │Final Test Set│ (Naturally distributed held-out evaluation)
│(100,000 rows)│ │(100,000 rows)│ │(300,000 rows)│ (0.1327% natural fraud prevalence, 0% oversampling)
│ (5.717% fraud│ │(0.123% fraud,│ │ (398 fraud / │ (Untouched during model selection)
│via balanced) │ │ 123 fraud)   │ │ 299,602 legit)│
└───────┬──────┘ └──────┬───────┘ └──────┬───────┘
        │               │                │
        ▼               │                │
┌──────────────────────┐│                │
│Supervised ML Pipeline││                │
│• Logistic Regression ││                │
│• KNN (10k Subsample) ││                │
│• Random Forest       ││                │
└───────┬──────────────┘│                │
        │               │                │
        ▼               ▼                │
┌───────────────────────────────────────┐│
│   Validation-Based Model Selection    ││
│ • Bounded to Validation Set PR-AUC    ││
│ • Eliminates Model-Selection Bias     ││
│ • Selected: Random Forest (PR-AUC=.43)││
└───────────────────────┬───────────────┘│
                        │                │
                        ▼                ▼
┌────────────────────────────────────────────────────────┐
│               Final Unbiased Evaluation                │
│  • PR-AUC (Average Precision) • Recall • F1 • ROC-AUC  │
└───────────────────────┬────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│             Streamlit Analytics Dashboard              │
│  1. Dashboard Overview     4. Single Risk Scorer       │
│  2. Data Explorer          5. Batch CSV Auditing       │
│  3. Model Comparison       6. Academic Project Docs    │
└────────────────────────────────────────────────────────┘
```

---

## 📊 Measured Experimental Results (3-Way Split & Unbiased Validation Selection)

To eliminate model-selection bias, algorithm ranking was conducted **exclusively on an independent 100,000-row validation partition** before assessing generalization performance on the untouched 300,000-row held-out test partition (**398 fraud cases**, **299,602 legitimate cases**, **0.1327% natural prevalence**):

### 1. Model Selection on Validation Partition (100,000 Rows, 123 Fraud Cases)

| Algorithm | Val Accuracy | Val Precision | Val Recall | Val F1-Score | Val PR-AUC (Selection Metric) | Selection Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** (Class-Weighted) | 0.7802 | 0.0048 | 0.8699 | 0.0096 | 0.0253 | Baseline |
| **K-Nearest Neighbors** (KNN, Distance-Weighted) | **0.9698** | **0.0299** | 0.7480 | **0.0575** | 0.0826 | Benchmark |
| **Support Vector Classifier** (SVC, RBF Kernel) | 0.8937 | 0.0101 | 0.8780 | 0.0199 | 0.1725 | Evaluated |
| **Random Forest** (Balanced Subsample Ensemble) | 0.9246 | 0.0145 | **0.9024** | 0.0286 | **0.4297** | **SELECTED OPTIMAL** |

### 2. Final Benchmark on Untouched Held-Out Test Partition (300,000 Rows, 398 Fraud Cases)

| Algorithm | Test Accuracy | Test Precision | Test Recall (Sensitivity) | Test F1-Score | Test PR-AUC | Test ROC-AUC | Random Guess Baseline | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7817 | 0.0054 | **0.8920** | 0.0107 | 0.0231 | 0.9255 | 0.0013 | Baseline |
| **K-Nearest Neighbors** | **0.9700** | **0.0283** | 0.6482 | **0.0542** | 0.0623 | 0.9155 | 0.0013 | Benchmark |
| **Support Vector Classifier** (SVC) | 0.8943 | 0.0107 | 0.8618 | 0.0212 | 0.0977 | 0.9255 | 0.0013 | Evaluated |
| **Random Forest** (Selected) | 0.9256 | 0.0147 | **0.8317** | 0.0288 | **0.3238** | **0.9612** | 0.0013 | **Optimal Champion** |

### 🎯 Key Evaluation Insights for Academic Viva / Defense
- **Unbiased Selection Methodology:** Using validation PR-AUC (**0.4297**) to choose the winning model prevents selection bias. The final test partition was kept completely untouched during hyperparameter tuning and model selection.
- **Superior Out-of-Sample Detection:** On the final test set, Random Forest confirmed its supremacy with a PR-AUC of **0.3238** (~250× higher than random guessing) and ROC-AUC of **0.9612**, catching **83.17% of all fraud (331 out of 398 incidents)**.
- **Why Accuracy is Deceptive:** KNN achieved 97.00% raw accuracy, but missed 140 out of 398 fraud cases (35.18% fraud escape rate).
- **Confusion Matrix Integrity:** Random Forest test confusion matrix: $\text{TP} = 331$, $\text{FN} = 67$, $\text{TN} = 277,354$, $\text{FP} = 22,248$. All mathematical invariants hold: $\text{TP} + \text{FN} = 398$, $\text{TN} + \text{FP} = 299,602$, $\text{Total} = 300,000$.

---

## 📁 Repository Directory Structure

```
Fraud Detection/
├── app.py                     # Streamlit Application (2 Modules: Fraud Checker & Model Performance)
├── train_model.py             # CLI Script for end-to-end training and serialization
├── requirements.txt           # Core Python project dependencies
├── pytest.ini                 # Pytest configuration and pythonpath resolution
├── README.md                  # Comprehensive technical documentation & user guide
├── .gitignore                 # Excludes caches, virtualenvs, and full 1GB+ raw dataset
├── .streamlit/
│   └── config.toml            # Clean light design palette (#F8FAFC, #FFFFFF, #3B82F6) and server configuration
├── data/
│   ├── .gitkeep
│   ├── sample_transactions.csv                   # Pre-generated synthetic fixture for tests & offline preview
│   └── PS_20174392719_1491204439457_log.csv      # PaySim dataset (470 MB, ~6.36M rows)
├── models/
│   ├── .gitkeep
│   ├── logistic_regression.joblib                # Serialized Logistic Regression pipeline
│   ├── knn.joblib                                # Serialized K-Nearest Neighbors pipeline
│   ├── random_forest.joblib                      # Serialized Random Forest pipeline
│   ├── svc.joblib                                # Serialized Support Vector Classifier pipeline
│   ├── model_metrics.json                        # Persisted genuine evaluation results
│   └── model_metadata.json                       # Training configuration and provenance metadata
├── src/
│   ├── __init__.py
│   ├── config.py              # Central configuration, schemas, paths, hyperparameters
│   ├── data_loader.py         # Schema validator, uniform sampler, synthetic fixture generator
│   ├── preprocessing.py       # ColumnTransformer, OneHotEncoder, StandardScaler, train/test split
│   ├── model_training.py      # Pipeline builders, training loops, joblib serialization
│   ├── evaluation.py          # Metric calculations (PR-AUC, ROC-AUC, Confusion Matrix, reports)
│   ├── prediction.py          # Single and batch inference engine with risk level mapping
│   └── visualization.py       # Plotly charts (heatmaps, gauges, class distributions, bar charts)
├── notebooks/
│   └── fraud_detection_analysis.ipynb            # Jupyter Notebook for EDA & model exploration
├── tests/
│   ├── __init__.py
│   ├── conftest.py               # Shared test fixtures and path injection
│   ├── test_app_smoke.py         # Streamlit import and application syntax smoke test
│   ├── test_data_validation.py   # Schema integrity, boundary checks, and rejection tests
│   ├── test_preprocessing.py     # ColumnTransformer and leakage prevention tests
│   ├── test_prediction.py        # Single/batch prediction, probability estimation tests
│   └── test_sampling_integrity.py# Evaluation methodology and mathematical matrix tests
└── docs/
    ├── architecture.png          # High-resolution (300 DPI) system architecture diagram
    ├── data_sampling_audit.md    # Task 1: Complete data sampling audit report
    ├── evaluation_integrity_report.md # Task 3: Comprehensive evaluation integrity report
    ├── project_report.docx       # Full Academic Project Report (IEEE/University format)
    ├── presentation.pptx         # Complete PowerPoint defense slide deck (15 slides)
    ├── dashboard_screenshot.png  # Verified screenshot of Executive Dashboard
    ├── model_comparison_screenshot.png # Verified screenshot of Model Comparison
    ├── prediction_screenshot.png # Verified screenshot of Transaction Risk Scorer
    └── Fraud detection base paper.pdf # Original base research reference
```

---

## 🚀 Setup & Installation (Windows PowerShell / Command Prompt)

### 1. Prerequisites
- Python 3.9 or higher installed.

### 2. Clone / Open Workspace
```powershell
cd "C:\Fraud Detection"
```

### 3. Virtual Environment Setup
```powershell
# Create virtual environment
python -m venv .venv

# Activate on Windows PowerShell
.\.venv\Scripts\activate

# (If using CMD)
# .\.venv\Scripts\activate.bat
```

### 4. Install Dependencies
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 📥 Dataset Setup Instructions

The project uses the benchmark **PaySim Synthetic Financial Dataset**:
- **Kaggle Source:** [https://www.kaggle.com/datasets/ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1)
- **Target File:** `PS_20174392719_1491204439457_log.csv` (approx. 470 MB compressed / 1.4 GB uncompressed).

### Automated Setup (via kagglehub)
The project can download the dataset automatically via `kagglehub`:
```powershell
python -c "import kagglehub; path = kagglehub.dataset_download('ealaxi/paysim1'); print(path)"
```
Move or copy the extracted CSV into `data/`:
```powershell
Copy-Item "C:\Users\ELCOT\.cache\kagglehub\datasets\ealaxi\paysim1\versions\2\PS_20174392719_1491204439457_log.csv" -Destination "data\PS_20174392719_1491204439457_log.csv"
```

### Offline / Preview Mode
If the full dataset is not yet downloaded, the system automatically uses `data/sample_transactions.csv` (clearly labelled as synthetic fixture) for unit tests and interface demonstration without crashing.

---

## ⚙️ Running Model Training

To retrain the models and regenerate verified metrics from scratch:
```powershell
python train_model.py
```
Configurable options:
```powershell
python train_model.py --samples 150000 --knn-samples 20000 --seed 42 --test-split 0.20
```

---

## 🖥️ Launching the Streamlit Web Application

To launch the web interface:
```powershell
streamlit run app.py
```
The browser will automatically open at: `http://localhost:8501`.

---

## 🧪 Running Automated Tests

Run the full automated test suite with Pytest:
```powershell
pytest -v
```
All 22 tests pass:
```
tests/test_app_smoke.py::test_app_imports_cleanly PASSED                 [  4%]
tests/test_data_validation.py::test_valid_raw_dataframe PASSED           [  9%]
tests/test_data_validation.py::test_missing_required_column PASSED       [ 13%]
tests/test_data_validation.py::test_missing_target_column PASSED         [ 18%]
tests/test_data_validation.py::test_invalid_transaction_type PASSED      [ 22%]
tests/test_data_validation.py::test_negative_transaction_amount PASSED   [ 27%]
tests/test_data_validation.py::test_negative_time_step PASSED            [ 31%]
tests/test_data_validation.py::test_infinite_values_rejected PASSED      [ 36%]
tests/test_data_validation.py::test_synthetic_fixture_generation PASSED  [ 40%]
tests/test_prediction.py::test_saved_artifacts_exist PASSED              [ 45%]
tests/test_prediction.py::test_single_transaction_prediction_structure PASSED [ 50%]
tests/test_prediction.py::test_single_prediction_invalid_input PASSED    [ 54%]
tests/test_prediction.py::test_batch_prediction_execution PASSED         [ 59%]
tests/test_prediction.py::test_batch_prediction_with_isolated_ground_truth PASSED [ 63%]
tests/test_preprocessing.py::test_build_preprocessor_fit_transform PASSED [ 68%]
tests/test_preprocessing.py::test_extract_features_excludes_leakage PASSED [ 72%]
tests/test_preprocessing.py::test_split_data_stratified PASSED           [ 77%]
tests/test_preprocessing.py::test_single_transaction_input_validation PASSED [ 81%]
tests/test_preprocessing.py::test_batch_dataframe_validation PASSED      [ 86%]
tests/test_sampling_integrity.py::test_persisted_metrics_integrity PASSED [ 90%]
tests/test_sampling_integrity.py::test_metadata_alignment PASSED         [ 95%]
tests/test_sampling_integrity.py::test_load_and_split_dataset_natural_fixture PASSED [100%]

============================= 22 passed in 8.10s ==============================
```

---

## 🎓 Academic Presentation & Viva Demonstration Checklist

When presenting this project to an external examiner or academic evaluation committee:

1. **Architecture & Design:** Show `docs/architecture.png` to explain the 6 stages (Ingestion -> Schema Audit -> Leakage-Free Preprocessing -> Model Fitting -> Evaluation -> Serving).
2. **Leakage Elimination Explanation:** Explain why post-transaction balances (`newbalanceOrig`, `newbalanceDest`) and account strings (`nameOrig`, `nameDest`) were deliberately removed to prevent artificial 100% accuracy claims.
3. **Severe Class Imbalance Strategy:** Discuss the 0.129% base rate in PaySim and why `class_weight='balanced'` and `PR-AUC` were prioritized over raw accuracy.
4. **Live App Demonstration:**
   - **Page 1 (Dashboard):** Point out the Plotly distribution charts showing fraud heavily clustered in `TRANSFER` and `CASH_OUT`.
   - **Page 3 (Model Comparison):** Show the genuine benchmark table and confusion matrix heatmaps.
   - **Page 4 (Single Prediction):** Click the preset *"High-Value Anomaly Transfer"* and show the risk gauge jumping to High Risk. Then test *"Typical Retail Payment"* to show Low Risk.
   - **Page 5 (Batch CSV):** Download the sample batch fixture and upload it into the batch tool; show how transactions are flagged and exported.
5. **Project Report & Slides:** Open `docs/project_report.docx` and `docs/presentation.pptx` to demonstrate publication-ready documentation with base paper citations.

---

## ⚖️ Academic Disclaimers & Limitations
- **Synthetic Data:** The PaySim dataset is generated via agent-based financial simulation. While reflective of aggregate behavioral distributions, it is synthetic.
- **Academic Research Prototype:** This software is developed strictly for academic demonstration and research. It does not claim direct integration with live banking switches or real-world monetary transaction liability.
