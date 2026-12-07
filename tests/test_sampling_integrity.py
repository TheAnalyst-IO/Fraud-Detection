"""
Automated Evaluation and Sampling Integrity Tests.
Verifies natural class distribution in held-out test sets, mathematical
confusion-matrix consistency, and alignment across metadata artifacts.
"""

import json
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.config import (
    MODEL_METRICS_PATH,
    MODEL_METADATA_PATH,
    SAMPLE_DATASET_PATH,
)
from src.data_loader import load_and_split_dataset_natural


def test_persisted_metrics_integrity():
    """
    Verifies that the persisted model_metrics.json satisfies all mathematical
    consistency checks required by the evaluation audit.
    """
    assert MODEL_METRICS_PATH.exists(), "models/model_metrics.json must exist"

    with open(MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    test_size = metrics["test_size"]
    pos_cases = metrics["positive_test_cases"]
    neg_cases = metrics["negative_test_cases"]

    # Overall size consistency
    assert pos_cases + neg_cases == test_size
    assert test_size == 300_000, f"Expected 300,000 evaluation rows, got {test_size}"

    # Natural fraud prevalence check: must be < 0.25% (natural is ~0.13%, NOT 8%)
    prev_pct = (pos_cases / test_size) * 100
    assert 0.05 < prev_pct < 0.25, f"Evaluation fraud prevalence {prev_pct:.4f}% is not natural (expected ~0.13%)"

    # Per-model confusion matrix consistency
    for model_name, model_eval in metrics["models"].items():
        cm = model_eval["confusion_matrix"]
        tn = cm["tn"]
        fp = cm["fp"]
        fn = cm["fn"]
        tp = cm["tp"]

        # Check 1: CM entries sum to actual test set size
        assert tn + fp + fn + tp == test_size, (
            f"{model_name}: CM sum ({tn+fp+fn+tp}) != test size ({test_size})"
        )

        # Check 2: TP + FN equals actual positive fraud cases
        assert tp + fn == pos_cases, (
            f"{model_name}: TP + FN ({tp+fn}) != fraud test cases ({pos_cases})"
        )

        # Check 3: TN + FP equals actual negative legitimate cases
        assert tn + fp == neg_cases, (
            f"{model_name}: TN + FP ({tn+fp}) != legit test cases ({neg_cases})"
        )


def test_metadata_alignment():
    """
    Verifies that model_metadata.json matches model_metrics.json exactly.
    """
    assert MODEL_METADATA_PATH.exists(), "models/model_metadata.json must exist"

    with open(MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["selected_model"] == metrics["selected_model"]
    assert meta["test_rows"] == metrics["test_size"]
    assert meta["test_fraud_cases"] == metrics["positive_test_cases"]
    assert "evaluation_sampling_integrity" in meta
    if "val_rows" in meta:
        assert meta["val_rows"] == metrics.get("validation_size")


def test_load_and_split_dataset_natural_fixture(tmp_path):
    """
    Tests load_and_split_dataset_natural on a small fixture to confirm
    independent 3-way train/val/test separation occurs before class-specific sampling.
    """
    # Create test CSV fixture
    fixture_path = tmp_path / "test_split_fixture.csv"
    n_rows = 1000
    df_raw = pd.DataFrame({
        "step": np.random.randint(1, 100, n_rows),
        "type": np.random.choice(["TRANSFER", "CASH_OUT", "PAYMENT"], n_rows),
        "amount": np.random.uniform(10, 1000, n_rows),
        "nameOrig": [f"C{i}" for i in range(n_rows)],
        "oldbalanceOrg": np.random.uniform(0, 1000, n_rows),
        "newbalanceOrig": np.random.uniform(0, 1000, n_rows),
        "nameDest": [f"M{i}" for i in range(n_rows)],
        "oldbalanceDest": np.random.uniform(0, 1000, n_rows),
        "newbalanceDest": np.random.uniform(0, 1000, n_rows),
        "isFraud": np.random.choice([0, 1], n_rows, p=[0.98, 0.02]),
        "isFlaggedFraud": [0] * n_rows,
    })
    df_raw.to_csv(fixture_path, index=False)

    df_train, df_val, df_test, split_meta = load_and_split_dataset_natural(
        csv_path=fixture_path,
        test_split_ratio=0.20,
        val_split_ratio=0.10,
        max_test_samples=200,
        max_val_samples=100,
        max_train_samples=400,
        random_seed=42,
        return_val=True,
    )

    assert len(df_test) <= 200
    assert len(df_val) <= 100
    assert len(df_train) <= 400
    assert split_meta["total_source_rows"] == n_rows
    assert (
        split_meta["train_partition_rows"]
        + split_meta["val_partition_rows"]
        + split_meta["test_partition_rows"]
        == n_rows
    )
