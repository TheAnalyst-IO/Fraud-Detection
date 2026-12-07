"""
Central Configuration Module for Online Payment Fraud Detection.
Consolidates all file paths, column definitions, feature schemas,
sampling parameters, and model hyperparameters.
"""

from pathlib import Path
from typing import List, Dict, Any

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
TESTS_DIR = BASE_DIR / "tests"

# Dataset file paths
DATASET_FILENAME = "PS_20174392719_1491204439457_log.csv"
DATASET_PATH = DATA_DIR / DATASET_FILENAME
SAMPLE_DATASET_FILENAME = "sample_transactions.csv"
SAMPLE_DATASET_PATH = DATA_DIR / SAMPLE_DATASET_FILENAME

# Model artifacts file paths
LOGISTIC_REGRESSION_PATH = MODELS_DIR / "logistic_regression.joblib"
KNN_PATH = MODELS_DIR / "knn.joblib"
RANDOM_FOREST_PATH = MODELS_DIR / "random_forest.joblib"
SVC_PATH = MODELS_DIR / "svc.joblib"
MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"

# Research Paper Reference
RESEARCH_PAPER_TITLE = "Online Payment Fraud Detection Using Machine Learning Techniques"
RESEARCH_PAPER_AUTHORS = "Sonam, Ifra Mazhar, Ayesha Sulthana"
RESEARCH_PAPER_AFFILIATION = "Ghousia College of Engineering, Ramanagara, India"
RESEARCH_PAPER_JOURNAL = "Iconic Research and Engineering Journals (IRE Journals), Vol. 9, Issue 6, Dec 2025"
RESEARCH_PAPER_ISSN = "2456-8880"
RESEARCH_PAPER_DOI = "https://doi.org/10.64388/IREV9I6-1713148"

# Raw PaySim Dataset Columns
EXPECTED_RAW_COLUMNS: List[str] = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

TARGET_COLUMN = "isFraud"

# Modeling Feature Space (Pre-transaction prediction to prevent target/temporal leakage)
MODEL_FEATURES: List[str] = ["step", "type", "amount"]
CATEGORICAL_FEATURES: List[str] = ["type"]
NUMERICAL_FEATURES: List[str] = ["step", "amount"]

# Excluded columns rationale:
# - 'isFraud': Target label
# - 'isFlaggedFraud': Heuristic/rule-based benchmark flag
# - 'nameOrig', 'nameDest': High cardinality account IDs, cause severe overfitting without behavioral history
# - 'newbalanceOrig', 'newbalanceDest': Post-transaction balance states, constitute temporal/target leakage in real-time scoring
EXCLUDED_FEATURES: List[str] = [
    "isFraud",
    "isFlaggedFraud",
    "nameOrig",
    "nameDest",
    "newbalanceOrig",
    "newbalanceDest",
    "oldbalanceOrg",
    "oldbalanceDest",
]

# Valid Transaction Types according to PaySim standard
VALID_TRANSACTION_TYPES: List[str] = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

# Experimental & Training Defaults (3-Way Partitioning to Eliminate Model-Selection Bias)
DEFAULT_RANDOM_SEED = 42
TEST_SPLIT_RATIO = 0.20
VAL_SPLIT_RATIO = 0.10

# Laptop-friendly deterministic sampling defaults
DEFAULT_MAX_TRAIN_SAMPLES = 100_000
DEFAULT_KNN_TRAIN_SAMPLES = 10_000
DEFAULT_SVC_TRAIN_SAMPLES = 5_000
DEFAULT_VAL_SAMPLES = 100_000
DEFAULT_TEST_SAMPLES = 300_000

# Evaluation Criteria: PR-AUC (Average Precision) chosen because fraud prevalence is < 0.2%
SELECTION_METRIC = "pr_auc"

# Model Hyperparameters
LOGISTIC_REGRESSION_CONFIG: Dict[str, Any] = {
    "C": 1.0,
    "penalty": "l2",
    "solver": "lbfgs",
    "class_weight": "balanced",
    "max_iter": 1000,
    "random_state": DEFAULT_RANDOM_SEED,
}

KNN_CONFIG: Dict[str, Any] = {
    "n_neighbors": 5,
    "weights": "distance",
    "algorithm": "auto",
    "metric": "minkowski",
    "p": 2,
    "n_jobs": -1,
}

RANDOM_FOREST_CONFIG: Dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 14,
    "min_samples_split": 10,
    "min_samples_leaf": 4,
    "class_weight": "balanced_subsample",
    "random_state": DEFAULT_RANDOM_SEED,
    "n_jobs": -1,
}

SVC_CONFIG: Dict[str, Any] = {
    "C": 1.0,
    "kernel": "rbf",
    "probability": True,
    "class_weight": "balanced",
    "random_state": DEFAULT_RANDOM_SEED,
}

AVAILABLE_MODELS: List[str] = [
    "random_forest",
    "svc",
    "knn",
    "logistic_regression",
]

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "random_forest": "Random Forest",
    "svc": "Support Vector Classifier (SVC)",
    "knn": "K-Nearest Neighbors (KNN)",
    "logistic_regression": "Logistic Regression",
}

# UI / Aesthetic Design System Tokens (Clean Light Theme Palette)
THEME_PAGE_BG = "#F8FAFC"
THEME_CARD_BG = "#FFFFFF"
THEME_PRIMARY_BLUE = "#3B82F6"
THEME_TEXT_DARK = "#0F172A"
THEME_TEXT_MUTED = "#64748B"
THEME_BORDER = "#E2E8F0"
THEME_SUCCESS = "#10B981"
THEME_DANGER = "#EF4444"
THEME_WARNING = "#F59E0B"

# Backwards compatibility tokens
THEME_NAVY_PRIMARY = "#3B82F6"
THEME_NAVY_BG = "#F8FAFC"
THEME_ACCENT_BLUE = "#3B82F6"
THEME_TEXT_LIGHT = "#0F172A"
