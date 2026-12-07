"""
Unit Tests for Data Schema and Validation Logic.
Verifies column checking, boundary checks, missing value handling,
and data integrity constraints.
"""

import pytest
import pandas as pd
import numpy as np

from src.data_loader import (
    validate_raw_dataframe,
    check_dataset_status,
    generate_synthetic_test_fixture,
    DataValidationError,
)
from src.config import EXPECTED_RAW_COLUMNS, TARGET_COLUMN


@pytest.fixture
def valid_dataframe():
    """Provides a small valid transactions DataFrame matching PaySim schema."""
    return pd.DataFrame({
        "step": [1, 2, 3],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
        "amount": [150.0, 50000.0, 2000.0],
        "nameOrig": ["C12345", "C67890", "C11223"],
        "oldbalanceOrg": [150.0, 50000.0, 2000.0],
        "newbalanceOrig": [0.0, 0.0, 0.0],
        "nameDest": ["M99887", "C33445", "C55667"],
        "oldbalanceDest": [0.0, 1000.0, 500.0],
        "newbalanceDest": [150.0, 51000.0, 2500.0],
        "isFraud": [0, 1, 0],
        "isFlaggedFraud": [0, 0, 0],
    })


def test_valid_raw_dataframe(valid_dataframe):
    """Checks that a correctly formatted DataFrame passes validation."""
    result = validate_raw_dataframe(valid_dataframe, require_target=True)
    assert result["is_valid"] is True
    assert result["row_count"] == 3
    assert result["total_nulls"] == 0
    assert result["target_distribution"][1] == 1
    assert result["target_distribution"][0] == 2


def test_missing_required_column(valid_dataframe):
    """Ensures validation fails when a mandatory column is dropped."""
    df_missing = valid_dataframe.drop(columns=["amount"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_raw_dataframe(df_missing)


def test_missing_target_column(valid_dataframe):
    """Ensures validation detects missing isFraud target when required."""
    df_no_target = valid_dataframe.drop(columns=[TARGET_COLUMN])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_raw_dataframe(df_no_target, require_target=True)


def test_invalid_transaction_type(valid_dataframe):
    """Ensures validation rejects unknown transaction types."""
    df_invalid = valid_dataframe.copy()
    df_invalid.loc[0, "type"] = "BITCOIN_WIRE"
    with pytest.raises(DataValidationError, match="Invalid transaction types detected"):
        validate_raw_dataframe(df_invalid)


def test_negative_transaction_amount(valid_dataframe):
    """Ensures validation rejects negative transaction amounts."""
    df_neg = valid_dataframe.copy()
    df_neg.loc[1, "amount"] = -500.0
    with pytest.raises(DataValidationError, match="negative transaction amounts"):
        validate_raw_dataframe(df_neg)


def test_negative_time_step(valid_dataframe):
    """Ensures validation rejects negative time step values."""
    df_step = valid_dataframe.copy()
    df_step.loc[0, "step"] = -1
    with pytest.raises(DataValidationError, match="negative time steps"):
        validate_raw_dataframe(df_step)


def test_infinite_values_rejected(valid_dataframe):
    """Ensures validation rejects infinite values in numeric columns."""
    df_inf = valid_dataframe.copy()
    df_inf.loc[0, "amount"] = np.inf
    with pytest.raises(DataValidationError, match="contains infinite values"):
        validate_raw_dataframe(df_inf)


def test_synthetic_fixture_generation(tmp_path):
    """Verifies synthetic test fixture generation produces valid records."""
    fixture_path = tmp_path / "test_fixture.csv"
    df_synth = generate_synthetic_test_fixture(output_path=fixture_path, num_records=50)
    assert len(df_synth) == 50
    assert fixture_path.exists()
    
    # Must pass raw schema validation
    val_res = validate_raw_dataframe(df_synth)
    assert val_res["is_valid"] is True
