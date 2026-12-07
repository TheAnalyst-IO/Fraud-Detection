"""
Model Evaluation and Metric Persistence Module.
Computes comprehensive performance metrics tailored for highly imbalanced fraud detection:
- Accuracy, Precision, Recall, F1-Score
- PR-AUC (Average Precision score) - primary metric for rare fraud
- ROC-AUC
- Confusion Matrix (TP, TN, FP, FN) with student-friendly explanations
- Model selection logic and JSON persistence.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import (
    MODEL_METRICS_PATH,
    MODEL_METADATA_PATH,
    SELECTION_METRIC,
    DEFAULT_RANDOM_SEED,
)


def evaluate_single_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> Dict[str, Any]:
    """
    Evaluates a trained model pipeline against the held-out test dataset.
    Never evaluates on synthetic test fixtures when generating official results.
    """
    y_pred = pipeline.predict(X_test)

    # Probabilities for positive class (Fraud = 1) if available
    has_proba = hasattr(pipeline.named_steps["classifier"], "predict_proba")
    y_prob = None
    if has_proba:
        try:
            proba_arr = pipeline.predict_proba(X_test)
            if proba_arr.shape[1] == 2:
                y_prob = proba_arr[:, 1]
            else:
                y_prob = proba_arr[:, 0]
        except Exception:
            y_prob = None

    # Calculate metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    roc_auc = None
    pr_auc = None
    pr_curve_data = None
    roc_curve_data = None

    if y_prob is not None:
        try:
            roc_auc = float(roc_auc_score(y_test, y_prob))
        except Exception:
            roc_auc = None

        try:
            pr_auc = float(average_precision_score(y_test, y_prob))
        except Exception:
            pr_auc = None

        try:
            # Downsampled curve points for lightweight persistence
            p_vals, r_vals, _ = precision_recall_curve(y_test, y_prob)
            step_idx = max(1, len(p_vals) // 50)
            pr_curve_data = {
                "precision": [round(float(v), 4) for v in p_vals[::step_idx]],
                "recall": [round(float(v), 4) for v in r_vals[::step_idx]],
            }
        except Exception:
            pr_curve_data = None

        try:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            step_idx = max(1, len(fpr) // 50)
            roc_curve_data = {
                "fpr": [round(float(v), 4) for v in fpr[::step_idx]],
                "tpr": [round(float(v), 4) for v in tpr[::step_idx]],
            }
        except Exception:
            roc_curve_data = None

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    total_test = len(y_test)
    positives = int((y_test == 1).sum())
    negatives = int((y_test == 0).sum())
    fraud_prevalence = round((positives / total_test) * 100, 4) if total_test > 0 else 0.0

    # Automated Evaluation Integrity Checks (Required by Task 3)
    if tn + fp + fn + tp != total_test:
        raise ValueError(f"Integrity check failed: CM sum {tn+fp+fn+tp} != test set size {total_test}")
    if tp + fn != positives:
        raise ValueError(f"Integrity check failed: TP ({tp}) + FN ({fn}) != actual fraud positives ({positives})")
    if tn + fp != negatives:
        raise ValueError(f"Integrity check failed: TN ({tn}) + FP ({fp}) != actual legitimate negatives ({negatives})")

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # Convert report to standard JSON serializable floats
    cleaned_report = {}
    for k, v in report.items():
        if isinstance(v, dict):
            cleaned_report[k] = {sub_k: round(float(sub_v), 4) for sub_k, sub_v in v.items()}
        else:
            cleaned_report[k] = round(float(v), 4)

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "explanations": {
            "true_positive": f"Correctly caught {tp:,} actual fraudulent transactions.",
            "true_negative": f"Correctly approved {tn:,} legitimate transactions.",
            "false_positive": f"Inconvenienced customers by flagging {fp:,} legitimate transactions as fraud.",
            "false_negative": f"Dangerous security breach: missed {fn:,} fraudulent transactions.",
        },
        "test_dataset_stats": {
            "total_test_samples": total_test,
            "positive_fraud_samples": positives,
            "negative_legit_samples": negatives,
            "fraud_prevalence_pct": fraud_prevalence,
        },
        "classification_report": cleaned_report,
        "curves": {
            "pr_curve": pr_curve_data,
            "roc_curve": roc_curve_data,
        },
    }


def evaluate_all_models(
    pipelines: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    training_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Evaluates all trained model pipelines.
    When validation data (X_val, y_val) is provided, model selection is performed
    strictly on the validation partition using PR-AUC (Average Precision) to
    eliminate model-selection bias, keeping the final test set untouched.
    """
    # 1. Validation Partition Evaluation (for unbiased model selection)
    val_results = {}
    best_model_name = None
    best_val_score = -1.0

    if X_val is not None and y_val is not None:
        for name, pipe in pipelines.items():
            val_eval = evaluate_single_model(pipe, X_val, y_val, name)
            val_results[name] = val_eval

            score = val_eval.get(SELECTION_METRIC)
            if score is None:
                score = val_eval.get("f1_score", 0.0)
            if score > best_val_score:
                best_val_score = score
                best_model_name = name

        selection_criterion = f"Highest {SELECTION_METRIC.upper()} on independent validation partition (unbiased model selection)"
        selection_score = round(best_val_score, 4)
    else:
        selection_criterion = f"Highest {SELECTION_METRIC.upper()} on held-out imbalanced test set"
        selection_score = 0.0

    # 2. Final Test Partition Evaluation (unbiased generalization benchmark)
    test_results = {}
    for name, pipe in pipelines.items():
        eval_dict = evaluate_single_model(pipe, X_test, y_test, name)
        if training_metadata and name in training_metadata:
            eval_dict["training_metadata"] = training_metadata[name]

        # Attach validation metrics to the model entry if available
        if name in val_results:
            eval_dict["validation_pr_auc"] = val_results[name].get("pr_auc")
            eval_dict["validation_metrics"] = {
                "accuracy": val_results[name].get("accuracy"),
                "precision": val_results[name].get("precision"),
                "recall": val_results[name].get("recall"),
                "f1_score": val_results[name].get("f1_score"),
                "pr_auc": val_results[name].get("pr_auc"),
                "roc_auc": val_results[name].get("roc_auc"),
            }

        test_results[name] = eval_dict

        # If no validation set was provided, fallback to test set score for selection
        if X_val is None or y_val is None:
            t_score = eval_dict.get(SELECTION_METRIC) or eval_dict.get("f1_score", 0.0)
            if t_score > best_val_score:
                best_val_score = t_score
                best_model_name = name
                selection_score = round(best_val_score, 4)

    summary = {
        "selected_model": best_model_name,
        "selection_criterion": selection_criterion,
        "selection_score": selection_score,
        "validation_size": len(y_val) if y_val is not None else None,
        "positive_validation_cases": int((y_val == 1).sum()) if y_val is not None else None,
        "negative_validation_cases": int((y_val == 0).sum()) if y_val is not None else None,
        "validation_summary": {
            name: {
                "pr_auc": v.get("pr_auc"),
                "roc_auc": v.get("roc_auc"),
                "recall": v.get("recall"),
                "precision": v.get("precision"),
                "f1_score": v.get("f1_score"),
                "accuracy": v.get("accuracy"),
            }
            for name, v in val_results.items()
        } if val_results else None,
        "test_size": len(y_test),
        "positive_test_cases": int((y_test == 1).sum()),
        "negative_test_cases": int((y_test == 0).sum()),
        "models": test_results,
    }

    return summary


def _to_serializable(val: Any) -> Any:
    """Recursively converts numpy scalars, arrays, and dictionaries to JSON serializable Python types."""
    if isinstance(val, dict):
        return {k: _to_serializable(v) for k, v in val.items()}
    elif isinstance(val, (list, tuple)):
        return [_to_serializable(v) for v in val]
    elif isinstance(val, (np.integer, np.int64, np.int32)):
        return int(val)
    elif isinstance(val, (np.floating, np.float64, np.float32)):
        return float(val)
    elif isinstance(val, np.ndarray):
        return val.tolist()
    return val


def persist_evaluation_results(
    evaluation_summary: Dict[str, Any],
    metadata_extra: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """
    Persists evaluation metrics and model provenance metadata to JSON files.
    """
    MODEL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    clean_summary = _to_serializable(evaluation_summary)
    with open(MODEL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(clean_summary, f, indent=2)

    meta = {
        "selected_model": evaluation_summary.get("selected_model"),
        "selection_criterion": evaluation_summary.get("selection_criterion"),
        "features": ["step", "type", "amount"],
        "random_seed": DEFAULT_RANDOM_SEED,
        "metrics_file": str(MODEL_METRICS_PATH),
    }
    if metadata_extra:
        meta.update(_to_serializable(metadata_extra))

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return str(MODEL_METRICS_PATH), str(MODEL_METADATA_PATH)


def load_persisted_metrics() -> Optional[Dict[str, Any]]:
    """
    Safely loads persisted evaluation metrics from disk.
    Returns None if file does not exist.
    """
    if not MODEL_METRICS_PATH.exists():
        return None
    try:
        with open(MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
