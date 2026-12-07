"""
Data Preprocessing and Pipeline Construction Module.
Builds scikit-learn ColumnTransformer and Pipeline components,
performs stratified train/test splitting without leakage,
and validates feature matrices for single and batch predictions.
"""

from typing import Tuple, Dict, Any, Union, List, Optional
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from src.config import (
    MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    VALID_TRANSACTION_TYPES,
    DEFAULT_RANDOM_SEED,
    TEST_SPLIT_RATIO,
)


class PreprocessingError(ValueError):
    """Raised when feature preprocessing or validation fails."""
    pass


def build_preprocessor() -> ColumnTransformer:
    """
    Constructs a ColumnTransformer that:
    1. Imputes (median) and scales numerical features ('step', 'amount').
    2. Imputes (most_frequent) and one-hot encodes categorical features ('type').
    
    Ensures identical transformation during both training and production inference.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[VALID_TRANSACTION_TYPES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def extract_features_and_target(
    df: pd.DataFrame,
    require_target: bool = True,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Extracts the approved predictive features (step, type, amount)
    and separates target (isFraud). Explicitly excludes post-transaction
    balances and identifiers to prevent data leakage.
    """
    for col in MODEL_FEATURES:
        if col not in df.columns:
            raise PreprocessingError(f"Missing required model feature: '{col}'")

    X = df[MODEL_FEATURES].copy()

    # Feature type validation
    if not pd.api.types.is_numeric_dtype(X["step"]):
        try:
            X["step"] = pd.to_numeric(X["step"])
        except Exception:
            raise PreprocessingError("Feature 'step' must be numeric.")

    if not pd.api.types.is_numeric_dtype(X["amount"]):
        try:
            X["amount"] = pd.to_numeric(X["amount"])
        except Exception:
            raise PreprocessingError("Feature 'amount' must be numeric.")

    # Validate non-negativity
    if (X["amount"] < 0).any():
        raise PreprocessingError("Feature 'amount' cannot contain negative values.")
    if (X["step"] < 0).any():
        raise PreprocessingError("Feature 'step' cannot contain negative values.")

    # Validate categorical type
    invalid_types = set(X["type"].dropna().unique()) - set(VALID_TRANSACTION_TYPES)
    if invalid_types:
        raise PreprocessingError(f"Unrecognized transaction type(s): {list(invalid_types)}")

    y = None
    if require_target:
        if TARGET_COLUMN not in df.columns:
            raise PreprocessingError(f"Target column '{TARGET_COLUMN}' is required.")
        y = df[TARGET_COLUMN].astype(int)

    return X, y


def split_data_stratified(
    df: pd.DataFrame,
    test_size: float = TEST_SPLIT_RATIO,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Performs stratified train/test split preserving the naturally imbalanced
    fraud class distribution in both splits.
    
    Crucial Rule: Preprocessing must NOT be fitted prior to splitting to prevent leakage.
    The held-out test set is left in its natural imbalanced state (no oversampling).
    """
    X, y = extract_features_and_target(df, require_target=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def validate_single_transaction_input(
    step: Union[int, float],
    transaction_type: str,
    amount: Union[int, float],
) -> pd.DataFrame:
    """
    Validates and formats input parameters for a single transaction inference request.
    Returns a single-row DataFrame ready for the prediction pipeline.
    """
    if step is None or amount is None or transaction_type is None:
        raise PreprocessingError("All transaction fields (step, type, amount) must be provided.")

    try:
        step_val = float(step)
    except (ValueError, TypeError):
        raise PreprocessingError(f"Transaction step '{step}' is invalid; must be numeric.")

    if step_val < 0 or not np.isfinite(step_val):
        raise PreprocessingError(f"Transaction step must be a finite non-negative number, got {step_val}.")

    try:
        amount_val = float(amount)
    except (ValueError, TypeError):
        raise PreprocessingError(f"Transaction amount '{amount}' is invalid; must be numeric.")

    if amount_val < 0 or not np.isfinite(amount_val):
        raise PreprocessingError(f"Transaction amount must be a finite non-negative number, got {amount_val}.")

    trans_type_clean = str(transaction_type).strip().upper()
    if trans_type_clean not in VALID_TRANSACTION_TYPES:
        raise PreprocessingError(
            f"Invalid transaction type '{trans_type_clean}'. Allowed: {VALID_TRANSACTION_TYPES}"
        )

    df_single = pd.DataFrame(
        [{"step": step_val, "type": trans_type_clean, "amount": amount_val}],
        columns=MODEL_FEATURES,
    )
    return df_single


def validate_batch_dataframe(
    df: pd.DataFrame,
    max_records: int = 100_000,
) -> pd.DataFrame:
    """
    Validates uploaded CSV data for batch inference.
    
    Rules:
    - Never requires isFraud column.
    - If isFraud is present, isolates it and never passes it as a feature.
    - Rejects files exceeding max_records for safety on client laptops.
    """
    if df.empty:
        raise PreprocessingError("The uploaded CSV contains no data rows.")

    if len(df) > max_records:
        raise PreprocessingError(
            f"Uploaded file has {len(df):,} rows, exceeding the safe limit of {max_records:,} rows."
        )

    missing_cols = [c for c in MODEL_FEATURES if c not in df.columns]
    if missing_cols:
        raise PreprocessingError(
            f"Batch CSV is missing required columns: {missing_cols}. "
            f"Required columns are: {MODEL_FEATURES}"
        )

    # Clean subset of features
    X_batch = df[MODEL_FEATURES].copy()

    # Drop or report any invalid records
    if X_batch.isnull().any().any():
        null_summary = X_batch.isnull().sum().to_dict()
        raise PreprocessingError(f"Batch file contains missing values: {null_summary}")

    # Validate types
    try:
        X_batch["step"] = pd.to_numeric(X_batch["step"])
        X_batch["amount"] = pd.to_numeric(X_batch["amount"])
    except Exception as e:
        raise PreprocessingError(f"Failed to parse numerical columns: {e}")

    if (X_batch["amount"] < 0).any():
        raise PreprocessingError("Batch contains records with negative amounts.")

    if (X_batch["step"] < 0).any():
        raise PreprocessingError("Batch contains records with negative time steps.")

    X_batch["type"] = X_batch["type"].astype(str).str.strip().str.upper()
    invalid_types = set(X_batch["type"].unique()) - set(VALID_TRANSACTION_TYPES)
    if invalid_types:
        raise PreprocessingError(
            f"Batch contains invalid transaction types: {list(invalid_types)}. "
            f"Valid types are: {VALID_TRANSACTION_TYPES}"
        )

    return X_batch
