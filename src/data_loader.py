"""
Data Loading and Validation Module.
Provides robust schema validation, deterministic uniform sampling across large CSV files,
synthetic testing fixture generation, and dataset integrity checks.
"""

import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import pandas as pd
import numpy as np

from src.config import (
    DATASET_PATH,
    SAMPLE_DATASET_PATH,
    EXPECTED_RAW_COLUMNS,
    TARGET_COLUMN,
    VALID_TRANSACTION_TYPES,
    DEFAULT_RANDOM_SEED,
    VAL_SPLIT_RATIO,
    DEFAULT_VAL_SAMPLES,
)


class DataValidationError(ValueError):
    """Raised when data fails schema or integrity validation."""
    pass


def check_dataset_status(dataset_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Checks if the PaySim dataset exists and reports file metadata.
    Does not assume existence or fabricate records.
    """
    path = Path(dataset_path or DATASET_PATH)
    sample_path = Path(SAMPLE_DATASET_PATH)

    status = {
        "dataset_exists": path.exists() and path.is_file(),
        "dataset_path": str(path),
        "dataset_size_bytes": path.stat().st_size if path.exists() else 0,
        "sample_fixture_exists": sample_path.exists() and sample_path.is_file(),
        "sample_fixture_path": str(sample_path),
    }

    if status["dataset_exists"]:
        status["dataset_size_mb"] = round(status["dataset_size_bytes"] / (1024 * 1024), 2)
    else:
        status["dataset_size_mb"] = 0.0

    return status


def validate_raw_dataframe(df: pd.DataFrame, require_target: bool = True) -> Dict[str, Any]:
    """
    Validates the schema and data types of a loaded transactions DataFrame.
    
    Checks:
    - Expected column presence
    - Missing values (NaN / Null)
    - Infinite or non-numeric values in numeric columns
    - Valid transaction types
    - Logical constraints (amount >= 0, step >= 1)
    """
    if df.empty:
        raise DataValidationError("The provided DataFrame is empty.")

    columns_to_check = EXPECTED_RAW_COLUMNS if require_target else [
        c for c in EXPECTED_RAW_COLUMNS if c != TARGET_COLUMN
    ]

    missing_cols = [c for c in columns_to_check if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required columns in dataset: {missing_cols}")

    # Check for NaN / null values
    null_counts = df[columns_to_check].isnull().sum().to_dict()
    total_nulls = sum(null_counts.values())

    # Check types and values in categorical 'type'
    invalid_types = set(df["type"].dropna().unique()) - set(VALID_TRANSACTION_TYPES)
    if invalid_types:
        raise DataValidationError(
            f"Invalid transaction types detected: {list(invalid_types)}. "
            f"Allowed types: {VALID_TRANSACTION_TYPES}"
        )

    # Check numeric columns for negatives, infinities, or invalid types
    numeric_cols = ["step", "amount"]
    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column '{col}' must be numeric.")
        
        # Check infinity
        if np.isinf(df[col]).any():
            raise DataValidationError(f"Column '{col}' contains infinite values.")

    # Logical validation: amount cannot be negative, step must be >= 0
    negative_amounts = (df["amount"] < 0).sum()
    if negative_amounts > 0:
        raise DataValidationError(f"Found {negative_amounts} records with negative transaction amounts.")

    invalid_steps = (df["step"] < 0).sum()
    if invalid_steps > 0:
        raise DataValidationError(f"Found {invalid_steps} records with negative time steps.")

    # Target column validation if present
    target_dist = {}
    if require_target and TARGET_COLUMN in df.columns:
        unique_targets = set(df[TARGET_COLUMN].dropna().unique())
        if not unique_targets.issubset({0, 1}):
            raise DataValidationError(
                f"Target column '{TARGET_COLUMN}' contains non-binary values: {unique_targets}"
            )
        target_dist = df[TARGET_COLUMN].value_counts().to_dict()

    return {
        "row_count": len(df),
        "column_count": len(df.columns),
        "total_nulls": total_nulls,
        "null_counts": null_counts,
        "target_distribution": target_dist,
        "is_valid": True,
    }


def load_dataset_uniform_sample(
    csv_path: Optional[Path] = None,
    max_samples: Optional[int] = 100_000,
    random_seed: int = DEFAULT_RANDOM_SEED,
    chunk_size: int = 250_000,
) -> pd.DataFrame:
    """
    Loads transactions with pure deterministic uniform sampling across the ENTIRE CSV file.
    Does NOT oversample fraud or distort class prevalence.
    Preserves natural financial distribution across the simulation timeline.
    """
    path = Path(csv_path or DATASET_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found at '{path}'. "
            "Please download the dataset from Kaggle or place it in the data/ directory."
        )

    # If no row limit requested, read directly
    if max_samples is None:
        df = pd.read_csv(path)
        validate_raw_dataframe(df)
        return df

    # First pass: count total lines
    total_rows = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for _ in f:
            total_rows += 1
    total_data_rows = max(0, total_rows - 1)  # Minus header

    if total_data_rows <= max_samples:
        df = pd.read_csv(path)
        validate_raw_dataframe(df)
        return df

    # Pure uniform random sampling across the file without class bias
    sample_fraction = min(1.0, (max_samples * 1.05) / total_data_rows)
    rng = np.random.RandomState(random_seed)

    sampled_chunks = []
    for chunk in pd.read_csv(path, chunksize=chunk_size):
        mask = rng.rand(len(chunk)) < sample_fraction
        sampled_chunks.append(chunk[mask])

    df_sampled = pd.concat(sampled_chunks, ignore_index=True)

    # Trim to exact requested max_samples uniformly
    if len(df_sampled) > max_samples:
        df_final = df_sampled.sample(n=max_samples, random_state=random_seed).reset_index(drop=True)
    else:
        df_final = df_sampled.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    validate_raw_dataframe(df_final)
    return df_final


def load_and_split_dataset_natural(
    csv_path: Optional[Path] = None,
    test_split_ratio: float = 0.20,
    val_split_ratio: float = 0.10,
    max_test_samples: int = 300_000,
    max_val_samples: int = 100_000,
    max_train_samples: int = 100_000,
    random_seed: int = DEFAULT_RANDOM_SEED,
    chunk_size: int = 500_000,
    return_val: bool = True,
) -> Tuple[Any, ...]:
    """
    Separates the original dataset into independent Training, Validation, and Held-Out Test
    partitions BEFORE applying any class-specific sampling.
    
    Rigorous 3-Way Methodology (Eliminating Model-Selection Bias):
    1. Every record in the dataset is deterministically assigned to either:
       - Held-Out Test Partition (20% of dataset)
       - Independent Validation Partition (10% of dataset)
       - Training Partition (70% of dataset)
    2. The Independent Validation Dataset is sampled UNIFORMLY from the Validation Partition
       WITHOUT ANY CLASS FILTERING, strictly preserving natural fraud prevalence (~0.13%).
       Used EXCLUSIVELY for algorithm benchmarking and model selection.
    3. The Held-Out Test Dataset is sampled UNIFORMLY from the Test Partition
       WITHOUT ANY CLASS FILTERING, strictly preserving natural fraud prevalence (~0.13%).
       Untouched during training and model selection; used solely for final performance reporting.
    4. Any legitimate-class downsampling needed for laptop compute constraints is performed
       EXCLUSIVELY within the Training Partition and documented in metadata.
    5. Zero overlap exists between training, validation, and test partitions.
    """
    path = Path(csv_path or DATASET_PATH)
    if not path.exists():
        raise FileNotFoundError(f"PaySim dataset not found at '{path}'.")

    rng = np.random.RandomState(random_seed)

    total_source_rows = 0
    source_fraud_count = 0
    source_legit_count = 0

    train_partition_rows = 0
    train_partition_fraud = 0
    val_partition_rows = 0
    val_partition_fraud = 0
    test_partition_rows = 0
    test_partition_fraud = 0

    test_subsample_chunks = []
    val_subsample_chunks = []
    train_fraud_chunks = []
    train_legit_chunks = []

    # Dynamically determine total file lines for correct rate calculation
    total_file_lines = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for _ in f:
            total_file_lines += 1
    total_data_rows = max(1, total_file_lines - 1)

    approx_test_rows = max(1, int(total_data_rows * test_split_ratio))
    test_subsample_rate = min(1.0, (max_test_samples * 1.05) / approx_test_rows)

    approx_val_rows = max(1, int(total_data_rows * val_split_ratio))
    val_subsample_rate = min(1.0, (max_val_samples * 1.05) / approx_val_rows)
    
    # Train legit subsample rate
    train_ratio = max(0.01, 1.0 - test_split_ratio - val_split_ratio)
    approx_train_legit = max(1, int(total_data_rows * train_ratio))
    train_legit_rate = min(1.0, (max_train_samples * 1.10) / approx_train_legit)

    for chunk in pd.read_csv(path, chunksize=chunk_size):
        n_chunk = len(chunk)
        total_source_rows += n_chunk
        
        fraud_in_chunk = (chunk[TARGET_COLUMN] == 1).sum()
        source_fraud_count += fraud_in_chunk
        source_legit_count += (n_chunk - fraud_in_chunk)

        # 1. Deterministic 3-way partition split (BEFORE ANY SAMPLING)
        r = rng.rand(n_chunk)
        is_test_mask = (r < test_split_ratio)
        is_val_mask = (r >= test_split_ratio) & (r < test_split_ratio + val_split_ratio)
        is_train_mask = (r >= test_split_ratio + val_split_ratio)

        # Held-out Test Partition
        chunk_test = chunk[is_test_mask]
        n_test_chunk = len(chunk_test)
        f_test_chunk = (chunk_test[TARGET_COLUMN] == 1).sum()
        test_partition_rows += n_test_chunk
        test_partition_fraud += f_test_chunk
        test_sample_mask = rng.rand(n_test_chunk) < test_subsample_rate
        test_subsample_chunks.append(chunk_test[test_sample_mask])

        # Independent Validation Partition
        chunk_val = chunk[is_val_mask]
        n_val_chunk = len(chunk_val)
        f_val_chunk = (chunk_val[TARGET_COLUMN] == 1).sum()
        val_partition_rows += n_val_chunk
        val_partition_fraud += f_val_chunk
        val_sample_mask = rng.rand(n_val_chunk) < val_subsample_rate
        val_subsample_chunks.append(chunk_val[val_sample_mask])

        # Training Partition (All fraud retained; legit sampled)
        chunk_train = chunk[is_train_mask]
        n_train_chunk = len(chunk_train)
        f_train_chunk = (chunk_train[TARGET_COLUMN] == 1).sum()
        train_partition_rows += n_train_chunk
        train_partition_fraud += f_train_chunk
        train_fraud_chunks.append(chunk_train[chunk_train[TARGET_COLUMN] == 1])
        train_legit_subset = chunk_train[chunk_train[TARGET_COLUMN] == 0]
        train_legit_mask = rng.rand(len(train_legit_subset)) < train_legit_rate
        train_legit_chunks.append(train_legit_subset[train_legit_mask])

    # Assemble final Held-Out Test Set (Natural Distribution)
    df_test_raw = pd.concat(test_subsample_chunks, ignore_index=True) if test_subsample_chunks else pd.DataFrame(columns=chunk.columns)
    if len(df_test_raw) > max_test_samples:
        df_test = df_test_raw.sample(n=max_test_samples, random_state=random_seed).reset_index(drop=True)
    else:
        df_test = df_test_raw.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Assemble final Independent Validation Set (Natural Distribution)
    df_val_raw = pd.concat(val_subsample_chunks, ignore_index=True) if val_subsample_chunks else pd.DataFrame(columns=chunk.columns)
    if len(df_val_raw) > max_val_samples:
        df_val = df_val_raw.sample(n=max_val_samples, random_state=random_seed).reset_index(drop=True)
    else:
        df_val = df_val_raw.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Assemble final Training Set (Class-conditioned within train partition ONLY)
    df_train_fraud = pd.concat(train_fraud_chunks, ignore_index=True) if train_fraud_chunks else pd.DataFrame(columns=chunk.columns)
    df_train_legit = pd.concat(train_legit_chunks, ignore_index=True) if train_legit_chunks else pd.DataFrame(columns=chunk.columns)

    needed_train_legit = max(0, max_train_samples - len(df_train_fraud))
    if len(df_train_legit) > needed_train_legit:
        sampled_train_legit = df_train_legit.sample(n=needed_train_legit, random_state=random_seed)
    else:
        sampled_train_legit = df_train_legit

    df_train = pd.concat([df_train_fraud, sampled_train_legit], ignore_index=True)
    df_train = df_train.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Statistics calculation
    test_fraud_observed = int((df_test[TARGET_COLUMN] == 1).sum()) if not df_test.empty else 0
    test_legit_observed = int((df_test[TARGET_COLUMN] == 0).sum()) if not df_test.empty else 0
    test_prevalence_pct = (test_fraud_observed / len(df_test) * 100) if len(df_test) > 0 else 0.0

    val_fraud_observed = int((df_val[TARGET_COLUMN] == 1).sum()) if not df_val.empty else 0
    val_legit_observed = int((df_val[TARGET_COLUMN] == 0).sum()) if not df_val.empty else 0
    val_prevalence_pct = (val_fraud_observed / len(df_val) * 100) if len(df_val) > 0 else 0.0

    train_fraud_observed = int((df_train[TARGET_COLUMN] == 1).sum()) if not df_train.empty else 0
    train_legit_observed = int((df_train[TARGET_COLUMN] == 0).sum()) if not df_train.empty else 0
    train_prevalence_pct = (train_fraud_observed / len(df_train) * 100) if len(df_train) > 0 else 0.0

    split_metadata = {
        "random_seed": random_seed,
        "test_split_ratio": test_split_ratio,
        "val_split_ratio": val_split_ratio,
        "train_split_ratio": round(1.0 - test_split_ratio - val_split_ratio, 4),
        "total_source_rows": total_source_rows,
        "source_fraud_count": source_fraud_count,
        "source_legit_count": source_legit_count,
        "source_fraud_prevalence_pct": round((source_fraud_count / total_source_rows) * 100, 6) if total_source_rows > 0 else 0.0,
        "train_partition_rows": train_partition_rows,
        "train_partition_fraud": train_partition_fraud,
        "train_partition_legit": train_partition_rows - train_partition_fraud,
        "train_partition_prevalence_pct": round((train_partition_fraud / train_partition_rows) * 100, 6) if train_partition_rows > 0 else 0.0,
        "train_sample_rows": len(df_train),
        "train_sample_fraud": train_fraud_observed,
        "train_sample_legit": train_legit_observed,
        "train_sample_prevalence_pct": round(train_prevalence_pct, 4),
        "val_partition_rows": val_partition_rows,
        "val_partition_fraud": val_partition_fraud,
        "val_partition_legit": val_partition_rows - val_partition_fraud,
        "val_partition_prevalence_pct": round((val_partition_fraud / val_partition_rows) * 100, 6) if val_partition_rows > 0 else 0.0,
        "val_sample_rows": len(df_val),
        "val_sample_fraud": val_fraud_observed,
        "val_sample_legit": val_legit_observed,
        "val_sample_prevalence_pct": round(val_prevalence_pct, 4),
        "test_partition_rows": test_partition_rows,
        "test_partition_fraud": test_partition_fraud,
        "test_partition_legit": test_partition_rows - test_partition_fraud,
        "test_partition_prevalence_pct": round((test_partition_fraud / test_partition_rows) * 100, 6) if test_partition_rows > 0 else 0.0,
        "test_sample_rows": len(df_test),
        "test_sample_fraud": test_fraud_observed,
        "test_sample_legit": test_legit_observed,
        "test_sample_prevalence_pct": round(test_prevalence_pct, 4),
        "evaluation_sampling_method": "Deterministic uniform sampling from independent validation and held-out test partitions without class filtering",
        "training_sampling_method": "All training-partition fraud cases preserved; training-partition legitimate cases downsampled",
        "model_selection_protocol": "Model selection performed strictly on the validation partition using PR-AUC; final test set kept completely untouched",
    }

    validate_raw_dataframe(df_train)
    if not df_val.empty:
        validate_raw_dataframe(df_val)
    validate_raw_dataframe(df_test)

    if return_val:
        return df_train, df_val, df_test, split_metadata
    return df_train, df_test, split_metadata


def generate_synthetic_test_fixture(
    output_path: Optional[Path] = None,
    num_records: int = 1_000,
    fraud_ratio: float = 0.05,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generates a synthetic financial dataset strictly for software testing,
    pipeline verification, and interface previews.
    
    Clearly labelled as synthetic. Never presented as real ML performance metrics.
    """
    rng = np.random.RandomState(random_seed)
    n_fraud = int(num_records * fraud_ratio)
    n_legit = num_records - n_fraud

    types = np.array(VALID_TRANSACTION_TYPES)
    # Fraud typically occurs predominantly in TRANSFER and CASH_OUT in PaySim
    legit_types = rng.choice(types, size=n_legit, p=[0.25, 0.35, 0.05, 0.25, 0.10])
    fraud_types = rng.choice(["TRANSFER", "CASH_OUT"], size=n_fraud, p=[0.5, 0.5])

    legit_steps = rng.randint(1, 744, size=n_legit)
    fraud_steps = rng.randint(1, 744, size=n_fraud)

    # Legit amounts log-normal distribution, fraud amounts typically larger
    legit_amounts = np.round(rng.exponential(scale=25_000, size=n_legit) + 10.0, 2)
    fraud_amounts = np.round(rng.uniform(100_000, 2_000_000, size=n_fraud), 2)

    legit_df = pd.DataFrame({
        "step": legit_steps,
        "type": legit_types,
        "amount": legit_amounts,
        "nameOrig": [f"C{rng.randint(100000000, 999999999)}" for _ in range(n_legit)],
        "oldbalanceOrg": np.round(rng.uniform(0, 100_000, size=n_legit), 2),
        "newbalanceOrig": np.round(rng.uniform(0, 100_000, size=n_legit), 2),
        "nameDest": [f"M{rng.randint(100000000, 999999999)}" for _ in range(n_legit)],
        "oldbalanceDest": np.round(rng.uniform(0, 50_000, size=n_legit), 2),
        "newbalanceDest": np.round(rng.uniform(0, 75_000, size=n_legit), 2),
        "isFraud": 0,
        "isFlaggedFraud": 0,
    })

    fraud_df = pd.DataFrame({
        "step": fraud_steps,
        "type": fraud_types,
        "amount": fraud_amounts,
        "nameOrig": [f"C{rng.randint(100000000, 999999999)}" for _ in range(n_fraud)],
        "oldbalanceOrg": fraud_amounts,
        "newbalanceOrig": 0.0,
        "nameDest": [f"C{rng.randint(100000000, 999999999)}" for _ in range(n_fraud)],
        "oldbalanceDest": 0.0,
        "newbalanceDest": fraud_amounts,
        "isFraud": 1,
        "isFlaggedFraud": 0,
    })

    combined_df = pd.concat([legit_df, fraud_df], ignore_index=True)
    combined_df = combined_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    target_file = Path(output_path or SAMPLE_DATASET_PATH)
    target_file.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(target_file, index=False)
    
    return combined_df
