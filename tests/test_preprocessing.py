"""
Unit Tests for Data Preprocessing and Transformation Pipeline.
Tests column transformations, one-hot encoding, feature extraction,
and stratified data partitioning.
"""

import pytest
import pandas as pd
import numpy as np

from src.preprocessing import (
    build_preprocessor,
    extract_features_and_target,
    split_data_stratified,
    validate_single_transaction_input,
    validate_batch_dataframe,
    PreprocessingError,
)
from src.config import MODEL_FEATURES, VALID_TRANSACTION_TYPES


@pytest.fixture
def sample_features_df():
    """Provides sample features with binary target."""
    return pd.DataFrame({
        "step": [1, 10, 100, 200, 300, 400],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN", "TRANSFER"],
        "amount": [50.0, 150000.0, 25000.0, 120.0, 4500.0, 800000.0],
        "isFraud": [0, 1, 0, 0, 0, 1],
    })


def test_build_preprocessor_fit_transform(sample_features_df):
    """Verifies that the ColumnTransformer fits and produces dense float array."""
    X = sample_features_df[MODEL_FEATURES]
    preprocessor = build_preprocessor()
    
    transformed = preprocessor.fit_transform(X)
    
    # 2 numeric (step, amount) + len(VALID_TRANSACTION_TYPES) one-hot columns
    expected_cols = 2 + len(VALID_TRANSACTION_TYPES)
    assert transformed.shape == (len(X), expected_cols)
    assert not np.isnan(transformed).any()


def test_extract_features_excludes_leakage():
    """Ensures feature extraction excludes post-transaction balances and identifiers."""
    df_raw = pd.DataFrame({
        "step": [1, 2],
        "type": ["PAYMENT", "TRANSFER"],
        "amount": [100.0, 5000.0],
        "nameOrig": ["C1", "C2"],
        "oldbalanceOrg": [100.0, 5000.0],
        "newbalanceOrig": [0.0, 0.0],  # Leakage column
        "nameDest": ["M1", "C3"],
        "oldbalanceDest": [0.0, 0.0],
        "newbalanceDest": [100.0, 5000.0],  # Leakage column
        "isFraud": [0, 1],
        "isFlaggedFraud": [0, 0],
    })

    X, y = extract_features_and_target(df_raw, require_target=True)
    assert list(X.columns) == MODEL_FEATURES
    assert "newbalanceOrig" not in X.columns
    assert "newbalanceDest" not in X.columns
    assert "nameOrig" not in X.columns
    assert len(y) == 2


def test_split_data_stratified(sample_features_df):
    """Verifies stratified splitting keeps fraud ratio aligned and splits cleanly."""
    X_train, X_test, y_train, y_test = split_data_stratified(
        sample_features_df, test_size=0.33, random_seed=42
    )
    assert len(X_train) == 4
    assert len(X_test) == 2
    assert (y_train == 1).sum() >= 1
    assert (y_test == 1).sum() >= 1


def test_single_transaction_input_validation():
    """Verifies input checking for single transaction scoring."""
    # Valid input
    df_valid = validate_single_transaction_input(step=12, transaction_type="TRANSFER", amount=45000.0)
    assert len(df_valid) == 1
    assert df_valid.iloc[0]["step"] == 12.0
    assert df_valid.iloc[0]["type"] == "TRANSFER"
    assert df_valid.iloc[0]["amount"] == 45000.0

    # Negative amount rejected
    with pytest.raises(PreprocessingError, match="non-negative number"):
        validate_single_transaction_input(step=12, transaction_type="TRANSFER", amount=-500)

    # Invalid type rejected
    with pytest.raises(PreprocessingError, match="Invalid transaction type"):
        validate_single_transaction_input(step=12, transaction_type="CRYPTOCURRENCY", amount=500)


def test_batch_dataframe_validation():
    """Tests validation of batch upload files."""
    valid_batch = pd.DataFrame({
        "step": [1, 2],
        "type": ["PAYMENT", "CASH_OUT"],
        "amount": [10.0, 500.0],
    })
    validated = validate_batch_dataframe(valid_batch)
    assert len(validated) == 2

    # Missing column rejected
    invalid_batch = pd.DataFrame({"step": [1], "amount": [10.0]})
    with pytest.raises(PreprocessingError, match="missing required columns"):
        validate_batch_dataframe(invalid_batch)
