"""
Prediction and Inference Service Module.
Handles single-transaction scoring, batch CSV predictions,
risk level categorizations, stage-by-stage pipeline execution,
and safe model deserialization.
"""

import time
from typing import Dict, Any, Tuple, Optional, Union, Generator
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

from src.config import (
    MODEL_FEATURES,
    VALID_TRANSACTION_TYPES,
    MODEL_DISPLAY_NAMES,
)
from src.preprocessing import (
    validate_single_transaction_input,
    validate_batch_dataframe,
    PreprocessingError,
)
from src.model_training import load_model_pipeline


# Cache loaded pipelines in-memory
_MODEL_CACHE: Dict[str, Pipeline] = {}


def get_cached_pipeline(model_name: str) -> Pipeline:
    """
    Returns an in-memory cached Pipeline instance, loading from disk on first request.
    """
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = load_model_pipeline(model_name)
    return _MODEL_CACHE[model_name]


def clear_model_cache():
    """Clears cached models, e.g. after retraining."""
    _MODEL_CACHE.clear()


def get_model_display_name(model_name: str) -> str:
    """Returns readable display name for model identifier."""
    return MODEL_DISPLAY_NAMES.get(model_name, model_name.replace("_", " ").title())


# =============================================================================
# 12-15 Second Premium Demonstration Presentation Stages Specification
# =============================================================================
TOTAL_PRESENTATION_SECONDS: float = 13.0

PRESENTATION_STAGES_SPEC = [
    {
        "id": 1,
        "name": "[1/6] Validating transaction inputs",
        "start_sec": 0.0,
        "end_sec": 2.0,
        "detail": "Verifying transaction parameter constraints and schema compliance",
    },
    {
        "id": 2,
        "name": "[2/6] Preparing feature vector",
        "start_sec": 2.0,
        "end_sec": 4.0,
        "detail": "Encoding categorical channel type and scaling numerical inputs",
    },
    {
        "id": 3,
        "name": "[3/6] Loading selected trained pipeline",
        "start_sec": 4.0,
        "end_sec": 6.0,
        "detail": "Deserializing trained classifier pipeline and decision parameters",
    },
    {
        "id": 4,
        "name": "[4/6] Executing model prediction",
        "start_sec": 6.0,
        "end_sec": 9.0,
        "detail": "Evaluating feature space against historical classification boundary",
    },
    {
        "id": 5,
        "name": "[5/6] Preparing risk-score visualization",
        "start_sec": 9.0,
        "end_sec": 11.0,
        "detail": "Formatting model-assigned risk score and explanatory narrative",
    },
    {
        "id": 6,
        "name": "[6/6] Finalizing prediction result",
        "start_sec": 11.0,
        "end_sec": 13.0,
        "detail": "Synthesizing classification verdict and academic disclosures",
    },
]


def compute_presentation_stage_states(
    elapsed_seconds: float,
    total_seconds: float = TOTAL_PRESENTATION_SECONDS,
    is_failed: bool = False,
    failed_stage_id: Optional[int] = None,
    failure_message: Optional[str] = None,
    active_model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes deterministic status for each of the 6 presentation stages,
    smooth progress percentage, and overall status based on elapsed presentation time.
    Provides non-blocking state computation for the animated console.
    """
    model_disp = get_model_display_name(active_model_name) if active_model_name else "Selected Model"
    stages_out = {}

    if is_failed:
        fail_id = failed_stage_id or 1
        for stg in PRESENTATION_STAGES_SPEC:
            s_id = stg["id"]
            name = stg["name"]
            if s_id == 3:
                name = f"[3/6] Loading selected trained pipeline ({model_disp})"
            elif s_id == 4:
                name = f"[4/6] Executing model prediction ({model_disp})"

            if s_id < fail_id:
                status = "COMPLETE"
                detail = stg["detail"]
            elif s_id == fail_id:
                status = "FAILED"
                detail = failure_message or "Execution failed"
            else:
                status = "STOPPED"
                detail = "Stage skipped due to previous error"

            stages_out[s_id] = {
                "id": s_id,
                "name": name,
                "status": status,
                "detail": detail,
            }

        return {
            "stages": stages_out,
            "progress_pct": int(max(0, min(100, (fail_id - 1) / len(PRESENTATION_STAGES_SPEC) * 100))),
            "overall_status": "FAILED",
            "is_complete": False,
            "elapsed_seconds": round(elapsed_seconds, 2),
            "total_seconds": total_seconds,
        }

    is_complete = elapsed_seconds >= total_seconds
    progress_ratio = min(1.0, max(0.0, elapsed_seconds / total_seconds))
    progress_pct = int(progress_ratio * 100)

    for stg in PRESENTATION_STAGES_SPEC:
        s_id = stg["id"]
        name = stg["name"]
        if s_id == 3:
            name = f"[3/6] Loading selected trained pipeline ({model_disp})"
        elif s_id == 4:
            name = f"[4/6] Executing model prediction ({model_disp})"

        if is_complete or elapsed_seconds >= stg["end_sec"]:
            status = "COMPLETE"
        elif elapsed_seconds >= stg["start_sec"]:
            status = "RUNNING"
        else:
            status = "PENDING"

        stages_out[s_id] = {
            "id": s_id,
            "name": name,
            "status": status,
            "detail": stg["detail"],
        }

    return {
        "stages": stages_out,
        "progress_pct": progress_pct,
        "overall_status": "COMPLETE" if is_complete else "PROCESSING",
        "is_complete": is_complete,
        "elapsed_seconds": round(min(elapsed_seconds, total_seconds), 2),
        "total_seconds": total_seconds,
    }


def run_prediction_pipeline_stages(
    step: Union[int, float],
    transaction_type: str,
    amount: Union[int, float],
    model_name: str = "random_forest",
) -> Generator[Dict[str, Any], None, None]:
    """
    Executes the 4 genuine prediction processing stages in order, yielding
    real execution status dictionaries for the animated processing console:

    01 — VALIDATING TRANSACTION INPUT
    02 — LOADING SAVED MODEL PIPELINE
    03 — RUNNING MODEL INFERENCE
    04 — PREPARING PREDICTION RESULT

    Stops immediately if any stage fails. Never produces simulated or fake messages.
    """
    model_display = get_model_display_name(model_name)

    # -------------------------------------------------------------------------
    # STAGE 01 — VALIDATING TRANSACTION INPUT
    # -------------------------------------------------------------------------
    stage1_name = "01 — VALIDATING TRANSACTION INPUT"
    yield {
        "stage_idx": 1,
        "stage_name": stage1_name,
        "status": "RUNNING",
        "message": f"Validating input parameters (step={step}, type={transaction_type}, amount={amount})...",
        "is_terminal": False,
        "result": None,
    }

    try:
        df_input = validate_single_transaction_input(
            step=step,
            transaction_type=transaction_type,
            amount=amount,
        )
    except Exception as e:
        yield {
            "stage_idx": 1,
            "stage_name": stage1_name,
            "status": "FAILED",
            "error": str(e),
            "message": f"Input validation failed: {e}",
            "is_terminal": True,
            "result": None,
        }
        return

    yield {
        "stage_idx": 1,
        "stage_name": stage1_name,
        "status": "COMPLETE",
        "message": f"Validated features: step={step}, type={str(transaction_type).upper()}, amount={float(amount):,.2f}",
        "is_terminal": False,
        "result": None,
    }

    # -------------------------------------------------------------------------
    # STAGE 02 — LOADING SAVED MODEL PIPELINE
    # -------------------------------------------------------------------------
    stage2_name = "02 — LOADING SAVED MODEL PIPELINE"
    yield {
        "stage_idx": 2,
        "stage_name": stage2_name,
        "status": "RUNNING",
        "message": f"Loading saved pipeline for '{model_display}'...",
        "is_terminal": False,
        "result": None,
    }

    try:
        pipeline = get_cached_pipeline(model_name)
    except Exception as e:
        yield {
            "stage_idx": 2,
            "stage_name": stage2_name,
            "status": "FAILED",
            "error": str(e),
            "message": f"Model pipeline loading failed for '{model_display}': {e}",
            "is_terminal": True,
            "result": None,
        }
        return

    yield {
        "stage_idx": 2,
        "stage_name": stage2_name,
        "status": "COMPLETE",
        "message": f"Loaded pipeline: {model_display}",
        "is_terminal": False,
        "result": None,
    }

    # -------------------------------------------------------------------------
    # STAGE 03 — RUNNING MODEL INFERENCE
    # -------------------------------------------------------------------------
    stage3_name = "03 — RUNNING MODEL INFERENCE"
    yield {
        "stage_idx": 3,
        "stage_name": stage3_name,
        "status": "RUNNING",
        "message": f"Executing inference with {model_display}...",
        "is_terminal": False,
        "result": None,
    }

    try:
        classifier = pipeline.named_steps["classifier"]
        raw_pred = int(pipeline.predict(df_input)[0])

        score = None
        score_label = "Model risk score"
        is_probability = False

        if hasattr(classifier, "predict_proba"):
            try:
                proba = pipeline.predict_proba(df_input)[0]
                if hasattr(classifier, "classes_") and 1 in classifier.classes_:
                    fraud_class_idx = list(classifier.classes_).index(1)
                else:
                    fraud_class_idx = 1 if len(proba) == 2 else 0
                score = float(proba[fraud_class_idx])
                score_label = "Model probability estimate — not validated for real-world risk calibration"
                is_probability = True
            except Exception:
                score = None
        elif hasattr(classifier, "decision_function"):
            try:
                dec = pipeline.decision_function(df_input)[0]
                score = float(dec)
                score_label = "SVC decision score" if model_name == "svc" else "Decision score"
                is_probability = False
            except Exception:
                score = None
    except Exception as e:
        yield {
            "stage_idx": 3,
            "stage_name": stage3_name,
            "status": "FAILED",
            "error": str(e),
            "message": f"Inference execution failed: {e}",
            "is_terminal": True,
            "result": None,
        }
        return

    yield {
        "stage_idx": 3,
        "stage_name": stage3_name,
        "status": "COMPLETE",
        "message": f"Inference complete: predicted class {raw_pred}",
        "is_terminal": False,
        "result": None,
    }

    # -------------------------------------------------------------------------
    # STAGE 04 — PREPARING PREDICTION RESULT
    # -------------------------------------------------------------------------
    stage4_name = "04 — PREPARING PREDICTION RESULT"
    yield {
        "stage_idx": 4,
        "stage_name": stage4_name,
        "status": "RUNNING",
        "message": "Formatting prediction result and explanation...",
        "is_terminal": False,
        "result": None,
    }

    is_fraud = (raw_pred == 1)
    readable_label = "POTENTIALLY FRAUDULENT" if is_fraud else "LIKELY LEGITIMATE"
    predicted_label = "Potentially Fraudulent" if is_fraud else "Legitimate"

    if is_fraud:
        plain_explanation = (
            "The model classified this transaction as suspicious based on the features it received. "
            "Additional verification may be appropriate."
        )
    else:
        plain_explanation = (
            "The model did not flag this transaction at its current decision threshold. "
            "This does not guarantee that the transaction is safe."
        )

    disclaimer = "Academic prototype using synthetic transaction data. Predictions are not guarantees."

    if is_probability:
        score_explanation = (
            "This percentage is an estimate produced by the model and is not a guarantee of the transaction's actual risk."
        )
    else:
        score_explanation = (
            "This score represents the model's raw decision value; positive values indicate fraud classification."
        )

    # Risk level categorization for backward compatibility
    if score is not None and is_probability:
        if score >= 0.70:
            risk_level = "HIGH RISK"
            status_color = "#ef4444"
        elif score >= 0.35:
            risk_level = "ELEVATED RISK"
            status_color = "#f59e0b"
        elif score >= 0.15:
            risk_level = "MODERATE RISK"
            status_color = "#eab308"
        else:
            risk_level = "LOW RISK"
            status_color = "#10b981"
    else:
        risk_level = "HIGH RISK" if is_fraud else "LOW RISK"
        status_color = "#ef4444" if is_fraud else "#10b981"

    explanations = []
    if str(transaction_type).upper() in ["TRANSFER", "CASH_OUT"]:
        explanations.append(
            f"Transaction type '{transaction_type}' carries historically higher fraud prevalence in financial datasets."
        )
    else:
        explanations.append(
            f"Transaction type '{transaction_type}' typically exhibits low fraud incidence."
        )

    if amount > 200_000:
        explanations.append(
            f"High transaction amount (${amount:,.2f}) significantly elevates the anomalous nature of this transfer."
        )
    elif amount < 50:
        explanations.append("Small transaction amount is within typical day-to-day retail boundaries.")

    if is_fraud:
        verdict_summary = (
            f"The model flagged this transaction as POTENTIALLY FRAUDULENT. "
            f"Requires secondary human review or multi-factor authorization before settlement."
        )
    else:
        verdict_summary = (
            f"The model evaluated this transaction as LEGITIMATE with no high-risk markers triggered. "
            f"Note: ML screening reduces risk but cannot guarantee an absolute zero risk of fraud."
        )

    result_payload = {
        "is_fraud": is_fraud,
        "raw_class": raw_pred,
        "readable_label": readable_label,
        "predicted_label": predicted_label,
        "model_assigned_score": round(score, 4) if score is not None else None,
        "model_assigned_score_pct": round(score * 100, 2) if (score is not None and is_probability) else None,
        "score": round(score, 4) if score is not None else None,
        "score_label": score_label,
        "score_explanation": score_explanation,
        "is_probability": is_probability,
        "plain_explanation": plain_explanation,
        "disclaimer": disclaimer,
        "risk_level": risk_level,
        "status_color": status_color,
        "model_used": model_name,
        "model_display_name": model_display,
        "transaction_summary": {
            "step": float(step),
            "type": str(transaction_type).upper(),
            "amount": float(amount),
        },
        "explanations": explanations,
        "verdict_summary": verdict_summary,
    }

    yield {
        "stage_idx": 4,
        "stage_name": stage4_name,
        "status": "COMPLETE",
        "message": f"Result prepared for {model_display}: {readable_label}",
        "is_terminal": True,
        "result": result_payload,
    }


def predict_single_transaction(
    step: Union[int, float],
    transaction_type: str,
    amount: Union[int, float],
    model_name: str = "random_forest",
) -> Dict[str, Any]:
    """
    Runs inference for an individual transaction with input validation,
    actual model score estimation, and explanatory commentary.
    Executes purely and measures actual model inference duration.
    """
    t_start = time.perf_counter()
    final_res = None
    for stage_update in run_prediction_pipeline_stages(step, transaction_type, amount, model_name):
        if stage_update["status"] == "FAILED":
            err_msg = stage_update.get("error", "Prediction stage failed")
            if stage_update["stage_idx"] == 1:
                raise PreprocessingError(err_msg)
            elif stage_update["stage_idx"] == 2:
                raise FileNotFoundError(err_msg)
            else:
                raise RuntimeError(err_msg)
        if stage_update.get("result") is not None:
            final_res = stage_update["result"]

    if final_res is None:
        raise RuntimeError("Prediction workflow ended without producing a result.")

    inference_duration_sec = time.perf_counter() - t_start
    final_res["actual_inference_duration_sec"] = round(inference_duration_sec, 6)
    return final_res


def predict_batch_transactions(
    df: pd.DataFrame,
    model_name: str = "random_forest",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Executes batch inference over an uploaded DataFrame.
    
    Safety Rules:
    - Never requires isFraud.
    - If isFraud is provided in upload, it is preserved strictly for retrospective metrics
      and is NEVER passed to the prediction pipeline.
    """
    # Check if ground truth was included
    ground_truth = None
    if "isFraud" in df.columns:
        ground_truth = df["isFraud"].copy()

    # Validate model input features
    X_features = validate_batch_dataframe(df)

    pipeline = get_cached_pipeline(model_name)

    # Predictions
    raw_preds = pipeline.predict(X_features)
    
    # Probabilities / scores
    scores = None
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        try:
            probas = pipeline.predict_proba(X_features)
            fraud_idx = (
                list(classifier.classes_).index(1)
                if hasattr(classifier, "classes_") and 1 in classifier.classes_
                else (1 if probas.shape[1] == 2 else 0)
            )
            scores = probas[:, fraud_idx]
        except Exception:
            scores = None
    elif hasattr(classifier, "decision_function"):
        try:
            scores = pipeline.decision_function(X_features)
        except Exception:
            scores = None

    results_df = df.copy()
    results_df["predicted_label"] = np.where(raw_preds == 1, "Potentially Fraudulent", "Legitimate")
    results_df["predicted_fraud_flag"] = raw_preds

    if scores is not None:
        results_df["model_assigned_score"] = np.round(scores, 4)
        if hasattr(classifier, "predict_proba"):
            results_df["model_assigned_score_pct"] = np.round(scores * 100, 2)

    total_records = len(results_df)
    fraud_count = int((raw_preds == 1).sum())
    legit_count = int((raw_preds == 0).sum())
    fraud_pct = round((fraud_count / total_records) * 100, 2) if total_records > 0 else 0.0

    summary = {
        "total_records": total_records,
        "predicted_fraud_count": fraud_count,
        "predicted_legit_count": legit_count,
        "predicted_fraud_pct": fraud_pct,
        "model_used": model_name,
        "model_display_name": get_model_display_name(model_name),
        "has_ground_truth": ground_truth is not None,
    }

    # If retrospective ground truth is available, compute quick comparison
    if ground_truth is not None:
        try:
            gt_int = ground_truth.astype(int)
            correct = int((raw_preds == gt_int).sum())
            summary["retrospective_accuracy"] = round((correct / total_records) * 100, 2)
            summary["actual_fraud_count"] = int((gt_int == 1).sum())
        except Exception:
            pass

    return results_df, summary
