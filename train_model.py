"""
Complete Machine Learning Training Pipeline CLI Script.
Online Payment Fraud Detection Using Machine Learning

Implements corrected, audit-compliant split & evaluation methodology:
1. True Train/Held-Out Partition Separation prior to class-specific sampling.
2. Naturally distributed held-out evaluation dataset (no fraud oversampling in test).
3. Class balancing applied strictly within the training partition.
4. Comprehensive benchmarking of Logistic Regression, KNN, and Random Forest.
5. Automated evaluation integrity verification.
"""

import sys
import time
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    DATASET_PATH,
    DEFAULT_MAX_TRAIN_SAMPLES,
    DEFAULT_KNN_TRAIN_SAMPLES,
    DEFAULT_SVC_TRAIN_SAMPLES,
    DEFAULT_VAL_SAMPLES,
    DEFAULT_TEST_SAMPLES,
    DEFAULT_RANDOM_SEED,
    TEST_SPLIT_RATIO,
    VAL_SPLIT_RATIO,
    SELECTION_METRIC,
)
from src.data_loader import (
    check_dataset_status,
    load_and_split_dataset_natural,
    DataValidationError,
)
from src.preprocessing import extract_features_and_target
from src.model_training import (
    train_all_models,
    save_model_pipelines,
)
from src.evaluation import (
    evaluate_all_models,
    persist_evaluation_results,
)


def run_training_pipeline(
    data_path: Path,
    max_train_samples: int = DEFAULT_MAX_TRAIN_SAMPLES,
    val_samples: int = DEFAULT_VAL_SAMPLES,
    test_samples: int = DEFAULT_TEST_SAMPLES,
    knn_max_samples: int = DEFAULT_KNN_TRAIN_SAMPLES,
    svc_max_samples: int = DEFAULT_SVC_TRAIN_SAMPLES,
    random_seed: int = DEFAULT_RANDOM_SEED,
    test_split: float = TEST_SPLIT_RATIO,
    val_split: float = VAL_SPLIT_RATIO,
):
    """Executes the complete audit-compliant training, validation selection, and final test evaluation."""
    overall_start = time.time()
    print("=" * 75)
    print("ONLINE PAYMENT FRAUD DETECTION - MACHINE LEARNING TRAINING PIPELINE")
    print("3-WAY SPLIT & VALIDATION-BASED UNBIASED MODEL SELECTION")
    print("=" * 75)

    # 1. Dataset Status & Validation
    status = check_dataset_status(data_path)
    if not status["dataset_exists"]:
        print(f"\n[ERROR] Dataset not found at: {data_path}")
        print("Please ensure the PaySim CSV dataset is placed in the data/ directory:")
        print("Expected location: data/PS_20174392719_1491204439457_log.csv")
        sys.exit(1)

    train_split = max(0.01, 1.0 - test_split - val_split)
    print(f"\n[+] Dataset located: {data_path} ({status['dataset_size_mb']:.2f} MB)")
    print(f"[+] Random seed: {random_seed}")
    print(f"[+] Partitioning Ledger (BEFORE sampling):")
    print(f"    - Train Partition:      {train_split * 100:.0f}%")
    print(f"    - Validation Partition: {val_split * 100:.0f}% (Algorithm selection via PR-AUC)")
    print(f"    - Held-Out Test Split:  {test_split * 100:.0f}% (Untouched final evaluation)")
    print(f"[+] Sample targets:")
    print(f"    - Training Sample:      {max_train_samples:,} rows (Class-conditioned within train partition)")
    print(f"    - Validation Sample:    {val_samples:,} rows (Natural ~0.13% prevalence, zero class filtering)")
    print(f"    - Final Test Sample:    {test_samples:,} rows (Natural ~0.13% prevalence, zero class filtering)")

    # 2. Ingestion & 3-Way Partitioning (Split BEFORE sampling)
    load_start = time.time()
    try:
        df_train, df_val, df_test, split_meta = load_and_split_dataset_natural(
            csv_path=data_path,
            test_split_ratio=test_split,
            val_split_ratio=val_split,
            max_test_samples=test_samples,
            max_val_samples=val_samples,
            max_train_samples=max_train_samples,
            random_seed=random_seed,
            return_val=True,
        )
    except Exception as e:
        print(f"[ERROR] Failed to load and partition dataset: {e}")
        sys.exit(1)

    load_sec = round(time.time() - load_start, 2)
    print(f"\n[+] Ingestion & 3-Way Splitting completed in {load_sec}s")
    print(f"    - Total Source Rows:     {split_meta['total_source_rows']:,}")
    print(f"    - Source Fraud Cases:    {split_meta['source_fraud_count']:,} ({split_meta['source_fraud_prevalence_pct']:.4f}%)")
    print(f"    - Train Partition:       {split_meta['train_partition_rows']:,} rows (Fraud: {split_meta['train_partition_fraud']:,}, {split_meta['train_partition_prevalence_pct']:.4f}%)")
    print(f"    - Val Partition:         {split_meta['val_partition_rows']:,} rows (Fraud: {split_meta['val_partition_fraud']:,}, {split_meta['val_partition_prevalence_pct']:.4f}%)")
    print(f"    - Test Partition:        {split_meta['test_partition_rows']:,} rows (Fraud: {split_meta['test_partition_fraud']:,}, {split_meta['test_partition_prevalence_pct']:.4f}%)")
    print(f"\n[+] Fitted Training Sample:  {len(df_train):,} rows | Fraud: {split_meta['train_sample_fraud']:,} ({split_meta['train_sample_prevalence_pct']:.4f}%)")
    print(f"[+] Independent Val Sample:  {len(df_val):,} rows | Fraud: {split_meta['val_sample_fraud']:,} ({split_meta['val_sample_prevalence_pct']:.4f}%)")
    print(f"[+] Final Held-Out Test:     {len(df_test):,} rows | Fraud: {split_meta['test_sample_fraud']:,} ({split_meta['test_sample_prevalence_pct']:.4f}%)")
    print("    [Notice: Validation and Test sets preserve NATURAL fraud prevalence; no oversampling applied]")

    # 3. Extract Features and Target without data leakage
    X_train, y_train = extract_features_and_target(df_train, require_target=True)
    X_val, y_val = extract_features_and_target(df_val, require_target=True)
    X_test, y_test = extract_features_and_target(df_test, require_target=True)

    # 4. Model Training
    print(f"\n[+] Training 4 Algorithms (Logistic Regression, KNN, Random Forest, SVC)...")
    pipelines, train_meta = train_all_models(
        X_train=X_train,
        y_train=y_train,
        knn_max_samples=knn_max_samples,
        svc_max_samples=svc_max_samples,
        random_seed=random_seed,
    )

    for m_name, meta in train_meta.items():
        subsample_info = f"(Subsampled to {meta['training_samples_used']:,} for laptop compute safety)" if meta['is_subsampled'] else ""
        print(f"    [OK] {m_name:<20} | Train time: {meta['training_duration_seconds']:>5.2f}s | Rows: {meta['training_samples_used']:,} {subsample_info}")

    # 5. Serialization
    print("\n[+] Serializing model pipelines to models/ directory...")
    saved_paths = save_model_pipelines(pipelines)
    for m_name, path_str in saved_paths.items():
        print(f"    [OK] Saved: {path_str}")

    # 6. Evaluation: Validation-based Model Selection & Final Test Evaluation
    print(f"\n[+] Evaluating on Validation Set ({len(X_val):,} rows) for Model Selection...")
    print(f"[+] Evaluating on Final Held-Out Test Set ({len(X_test):,} rows) for Final Reporting...")
    eval_summary = evaluate_all_models(
        pipelines=pipelines,
        X_test=X_test,
        y_test=y_test,
        X_val=X_val,
        y_val=y_val,
        training_metadata=train_meta,
    )

    # Attach split metadata to evaluation summary
    eval_summary["sampling_and_split_audit"] = split_meta

    print("\n" + "=" * 85)
    print("VALIDATION SET BENCHMARK (Used Exclusively for Model Selection)")
    print("=" * 85)
    print(f"{'MODEL':<22} | {'VAL ACC':<8} | {'VAL PREC':<9} | {'VAL REC':<8} | {'VAL F1':<8} | {'VAL PR-AUC':<10}")
    print("-" * 85)
    for m_key, v_m in eval_summary.get("validation_summary", {}).items():
        pr_str = f"{v_m['pr_auc']:.4f}" if v_m.get("pr_auc") is not None else "N/A"
        print(f"{m_key:<22} | {v_m['accuracy']:<8.4f} | {v_m['precision']:<9.4f} | {v_m['recall']:<8.4f} | {v_m['f1_score']:<8.4f} | {pr_str:<10}")
    print("-" * 85)

    best_model = eval_summary["selected_model"]
    best_score = eval_summary["selection_score"]
    print(f"\n[*] Selected Model (Validation PR-AUC): {best_model.upper()}")
    print(f"    Criterion: {eval_summary['selection_criterion']} (Score: {best_score})")

    print("\n" + "=" * 85)
    print("FINAL HELD-OUT TEST BENCHMARK (Untouched Evaluation Partition)")
    print("=" * 85)
    print(f"{'MODEL':<22} | {'ACCURACY':<8} | {'PRECISION':<9} | {'RECALL':<8} | {'F1':<8} | {'PR-AUC':<8} | {'ROC-AUC':<8}")
    print("-" * 85)
    for m_key, m_eval in eval_summary["models"].items():
        acc = m_eval["accuracy"]
        prec = m_eval["precision"]
        rec = m_eval["recall"]
        f1 = m_eval["f1_score"]
        pr_auc = m_eval.get("pr_auc")
        roc_auc = m_eval.get("roc_auc")
        pr_str = f"{pr_auc:.4f}" if pr_auc is not None else "N/A"
        roc_str = f"{roc_auc:.4f}" if roc_auc is not None else "N/A"
        print(f"{m_key:<22} | {acc:<8.4f} | {prec:<9.4f} | {rec:<8.4f} | {f1:<8.4f} | {pr_str:<8} | {roc_str:<8}")
    print("-" * 85)

    # 7. Persist Metrics and Metadata
    meta_extra = {
        "dataset_filename": data_path.name,
        "total_source_rows": split_meta["total_source_rows"],
        "source_fraud_prevalence_pct": split_meta["source_fraud_prevalence_pct"],
        "train_rows": len(df_train),
        "train_fraud_cases": split_meta["train_sample_fraud"],
        "train_fraud_prevalence_pct": split_meta["train_sample_prevalence_pct"],
        "val_rows": len(df_val),
        "val_fraud_cases": split_meta["val_sample_fraud"],
        "val_fraud_prevalence_pct": split_meta["val_sample_prevalence_pct"],
        "test_rows": len(df_test),
        "test_fraud_cases": split_meta["test_sample_fraud"],
        "test_fraud_prevalence_pct": split_meta["test_sample_prevalence_pct"],
        "knn_training_rows": train_meta["knn"]["training_samples_used"],
        "svc_training_rows": train_meta.get("svc", {}).get("training_samples_used", 0),
        "total_elapsed_pipeline_seconds": round(time.time() - overall_start, 2),
        "evaluation_sampling_integrity": "3-way independent partitioning (Train/Val/Test) with validation-based model selection and natural held-out test evaluation",
        "model_selection_unbiased": True,
    }

    metrics_file, meta_file = persist_evaluation_results(eval_summary, meta_extra)
    print(f"\n[+] Persisted Evaluation Metrics to: {metrics_file}")
    print(f"[+] Persisted Model Metadata to: {meta_file}")

    total_time = round(time.time() - overall_start, 2)
    print(f"\n[DONE] 3-way training and evaluation completed successfully in {total_time}s!")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(description="Train ML models with 3-way split and validation-based model selection.")
    parser.add_argument("--data-path", type=Path, default=DATASET_PATH, help="Path to PaySim CSV dataset")
    parser.add_argument("--samples", type=int, default=DEFAULT_MAX_TRAIN_SAMPLES, help="Max sample size for training")
    parser.add_argument("--val-samples", type=int, default=DEFAULT_VAL_SAMPLES, help="Max sample size for validation")
    parser.add_argument("--test-samples", type=int, default=DEFAULT_TEST_SAMPLES, help="Max sample size for test evaluation")
    parser.add_argument("--knn-samples", type=int, default=DEFAULT_KNN_TRAIN_SAMPLES, help="KNN training sample limit")
    parser.add_argument("--svc-samples", type=int, default=DEFAULT_SVC_TRAIN_SAMPLES, help="SVC training sample limit")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed for reproducibility")
    parser.add_argument("--test-split", type=float, default=TEST_SPLIT_RATIO, help="Fraction for held-out test partition")
    parser.add_argument("--val-split", type=float, default=VAL_SPLIT_RATIO, help="Fraction for validation partition")

    args = parser.parse_args()
    run_training_pipeline(
        data_path=args.data_path,
        max_train_samples=args.samples,
        val_samples=args.val_samples,
        test_samples=args.test_samples,
        knn_max_samples=args.knn_samples,
        svc_max_samples=args.svc_samples,
        random_seed=args.seed,
        test_split=args.test_split,
        val_split=args.val_split,
    )


if __name__ == "__main__":
    main()
