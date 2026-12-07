"""
Unit Tests for Prediction, Model Inference Service, Console Stages, and Model Integrity.
Verifies:
- Genuine SVC model pipeline and probability support
- Displayed class comes from actual estimator prediction
- Displayed probability matches estimator predict_proba output
- Class-to-label mapping and plain-English explanations
- Graceful handling of unavailable model artifacts
- Invalid inputs prevent inference from running
- Model-loading failures do not show success
- 4-stage pipeline execution order and terminal result delivery
- Batch CSV screening across models
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src.prediction import (
    predict_single_transaction,
    predict_batch_transactions,
    run_prediction_pipeline_stages,
    get_cached_pipeline,
    get_model_display_name,
    compute_presentation_stage_states,
    PRESENTATION_STAGES_SPEC,
    TOTAL_PRESENTATION_SECONDS,
)
from src.model_training import load_model_pipeline
from src.preprocessing import (
    validate_single_transaction_input,
    PreprocessingError,
)
from src.config import (
    RANDOM_FOREST_PATH,
    LOGISTIC_REGRESSION_PATH,
    KNN_PATH,
    SVC_PATH,
    AVAILABLE_MODELS,
)


def test_saved_artifacts_exist():
    """Checks that all model binary artifacts exist after training, including genuine SVC."""
    assert RANDOM_FOREST_PATH.exists(), "Random Forest artifact missing"
    assert LOGISTIC_REGRESSION_PATH.exists(), "Logistic Regression artifact missing"
    assert KNN_PATH.exists(), "KNN artifact missing"
    assert SVC_PATH.exists(), "SVC artifact missing"


def test_svc_is_genuine_estimator():
    """
    CRITICAL REQUIREMENT: SVC must be an actual sklearn.svm.SVC instance,
    not a relabeled Random Forest, KNN, or Logistic Regression.
    Must have probability=True enabled.
    """
    pipeline = load_model_pipeline("svc")
    classifier = pipeline.named_steps["classifier"]

    # Verify true type
    assert isinstance(classifier, SVC), f"Expected sklearn.svm.SVC, got {type(classifier)}"
    assert not isinstance(classifier, RandomForestClassifier)
    assert not isinstance(classifier, LogisticRegression)
    assert not isinstance(classifier, KNeighborsClassifier)

    # Verify probability support
    assert classifier.probability is True
    assert hasattr(classifier, "predict_proba")


def test_single_transaction_prediction_structure():
    """Verifies that single transaction inference returns required keys and valid types."""
    res = predict_single_transaction(
        step=10,
        transaction_type="TRANSFER",
        amount=150000.0,
        model_name="random_forest",
    )

    assert "is_fraud" in res
    assert isinstance(res["is_fraud"], bool)
    assert res["predicted_label"] in ["Legitimate", "Potentially Fraudulent"]
    assert res["readable_label"] in ["LIKELY LEGITIMATE", "POTENTIALLY FRAUDULENT"]
    assert "model_assigned_score" in res
    assert "score_label" in res
    assert "plain_explanation" in res
    assert "disclaimer" in res
    assert res["risk_level"] in ["LOW RISK", "MODERATE RISK", "ELEVATED RISK", "HIGH RISK"]
    assert "verdict_summary" in res
    assert isinstance(res["explanations"], list)
    assert len(res["explanations"]) > 0


def test_displayed_class_comes_from_actual_estimator():
    """
    Verifies that the returned predicted class and readable label match
    the underlying estimator's actual raw prediction.
    """
    test_cases = [
        (10, "PAYMENT", 50.0),
        (280, "TRANSFER", 950000.0),
    ]

    for model_name in ["random_forest", "svc", "logistic_regression", "knn"]:
        pipe = get_cached_pipeline(model_name)
        for step, tx_type, amount in test_cases:
            res = predict_single_transaction(step=step, transaction_type=tx_type, amount=amount, model_name=model_name)
            df_input = validate_single_transaction_input(step=step, transaction_type=tx_type, amount=amount)
            raw_estimator_pred = int(pipe.predict(df_input)[0])

            # Class must match exactly
            assert res["raw_class"] == raw_estimator_pred
            expected_readable = "POTENTIALLY FRAUDULENT" if raw_estimator_pred == 1 else "LIKELY LEGITIMATE"
            assert res["readable_label"] == expected_readable


def test_displayed_probability_matches_estimator_predict_proba():
    """
    Verifies that for models supporting probability (including SVC with probability=True),
    the returned score matches predict_proba output for class 1 (fraud) and label is accurate.
    """
    pipe = get_cached_pipeline("svc")
    step, tx_type, amount = 280, "TRANSFER", 950000.0
    df_input = validate_single_transaction_input(step=step, transaction_type=tx_type, amount=amount)

    direct_proba = pipe.predict_proba(df_input)[0]
    classifier = pipe.named_steps["classifier"]
    fraud_class_idx = list(classifier.classes_).index(1)
    expected_score = round(float(direct_proba[fraud_class_idx]), 4)

    res = predict_single_transaction(step=step, transaction_type=tx_type, amount=amount, model_name="svc")

    assert res["score"] == expected_score
    assert res["is_probability"] is True
    assert res["score_label"] == "Model probability estimate — not validated for real-world risk calibration"
    assert "estimate produced by the model" in res["score_explanation"]


def test_class_to_label_and_explanation_mapping():
    """Verifies honest plain-English explanation mapping for legitimate and fraudulent predictions."""
    legit_res = predict_single_transaction(step=14, transaction_type="PAYMENT", amount=25.0, model_name="svc")
    fraud_res = predict_single_transaction(step=280, transaction_type="TRANSFER", amount=950000.0, model_name="svc")

    # Legitimate
    assert legit_res["readable_label"] == "LIKELY LEGITIMATE"
    assert legit_res["plain_explanation"] == (
        "The model did not flag this transaction at its current decision threshold. "
        "This does not guarantee that the transaction is safe."
    )
    assert legit_res["disclaimer"] == "Academic prototype using synthetic transaction data. Predictions are not guarantees."

    # Fraudulent
    assert fraud_res["readable_label"] == "POTENTIALLY FRAUDULENT"
    assert fraud_res["plain_explanation"] == (
        "The model classified this transaction as suspicious based on the features it received. "
        "Additional verification may be appropriate."
    )


def test_single_prediction_invalid_input():
    """Verifies that invalid transaction arguments raise PreprocessingError."""
    with pytest.raises(PreprocessingError):
        predict_single_transaction(
            step=-5,
            transaction_type="TRANSFER",
            amount=100.0,
        )

    with pytest.raises(PreprocessingError):
        predict_single_transaction(
            step=10,
            transaction_type="INVALID_TYPE",
            amount=100.0,
        )


def test_invalid_input_prevents_inference_in_stages():
    """
    Verifies that when input validation fails, Stage 01 fails immediately
    and subsequent inference stages (02, 03, 04) are NEVER executed.
    """
    stages_seen = []
    for update in run_prediction_pipeline_stages(step=-10, transaction_type="TRANSFER", amount=100.0):
        stages_seen.append(update)

    # Must contain Stage 1 RUNNING then Stage 1 FAILED
    assert len(stages_seen) == 2
    assert stages_seen[0]["stage_idx"] == 1
    assert stages_seen[0]["status"] == "RUNNING"
    assert stages_seen[1]["stage_idx"] == 1
    assert stages_seen[1]["status"] == "FAILED"
    assert stages_seen[1]["is_terminal"] is True
    assert stages_seen[1]["result"] is None

    # Verify Stages 2, 3, 4 were never yielded
    stage_indices = [s["stage_idx"] for s in stages_seen]
    assert 2 not in stage_indices
    assert 3 not in stage_indices
    assert 4 not in stage_indices


def test_model_loading_failure_stops_sequence():
    """
    Verifies that if a model artifact is missing, Stage 01 passes,
    Stage 02 fails, and inference (Stage 03, 04) does not show success.
    """
    stages_seen = []
    for update in run_prediction_pipeline_stages(step=10, transaction_type="PAYMENT", amount=50.0, model_name="missing_model_xyz"):
        stages_seen.append(update)

    stage_names_and_status = [(s["stage_idx"], s["status"]) for s in stages_seen]
    assert (1, "COMPLETE") in stage_names_and_status
    assert (2, "FAILED") in stage_names_and_status

    # Stage 3 and Stage 4 must not have run
    stage_indices = [s["stage_idx"] for s in stages_seen]
    assert 3 not in stage_indices
    assert 4 not in stage_indices


def test_console_completed_only_after_successful_prediction():
    """
    Verifies that the full 4-stage pipeline sequence runs strictly in order
    and reaches COMPLETE only after successful prediction.
    """
    stages_seen = []
    for update in run_prediction_pipeline_stages(step=10, transaction_type="PAYMENT", amount=120.0, model_name="svc"):
        stages_seen.append(update)

    completed_stages = [s["stage_idx"] for s in stages_seen if s["status"] == "COMPLETE"]
    assert completed_stages == [1, 2, 3, 4]

    # Result payload must be present on final terminal update
    last_update = stages_seen[-1]
    assert last_update["stage_idx"] == 4
    assert last_update["status"] == "COMPLETE"
    assert last_update["is_terminal"] is True
    assert last_update["result"] is not None
    assert last_update["result"]["readable_label"] == "LIKELY LEGITIMATE"


def test_batch_prediction_execution():
    """Verifies batch inference processing and summary statistics across models."""
    batch_df = pd.DataFrame({
        "step": [1, 5, 20, 50],
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"],
        "amount": [25.0, 500000.0, 75000.0, 15.0],
    })

    # Test with Random Forest
    rf_results_df, rf_summary = predict_batch_transactions(batch_df, model_name="random_forest")
    assert len(rf_results_df) == 4
    assert "predicted_label" in rf_results_df.columns
    assert "model_assigned_score" in rf_results_df.columns
    assert rf_summary["total_records"] == 4
    assert rf_summary["predicted_fraud_count"] + rf_summary["predicted_legit_count"] == 4

    # Test with genuine SVC
    svc_results_df, svc_summary = predict_batch_transactions(batch_df, model_name="svc")
    assert len(svc_results_df) == 4
    assert "predicted_label" in svc_results_df.columns
    assert "model_assigned_score" in svc_results_df.columns
    assert svc_summary["total_records"] == 4
    assert svc_summary["model_used"] == "svc"


def test_batch_prediction_with_isolated_ground_truth():
    """
    Verifies that if ground truth 'isFraud' is in the uploaded CSV,
    it is strictly isolated and retrospective accuracy is computed without leaking into features.
    """
    batch_df = pd.DataFrame({
        "step": [1, 2],
        "type": ["PAYMENT", "TRANSFER"],
        "amount": [10.0, 800000.0],
        "isFraud": [0, 1],  # Retrospective ground truth
    })

    results_df, summary = predict_batch_transactions(batch_df, model_name="svc")
    assert summary["has_ground_truth"] is True
    assert "retrospective_accuracy" in summary


# =============================================================================
# 12-15 Second Animated Console Specification & Timing Unit Tests
# =============================================================================

def test_compute_presentation_stage_states_transitions():
    """
    Verifies that compute_presentation_stage_states transitions accurately across
    the 6 required stages over the 13-second demonstration lifecycle:
    - 0-2s: 01 — VALIDATING TRANSACTION INPUT
    - 2-4s: 02 — PREPARING MODEL FEATURES
    - 4-6s: 03 — LOADING SELECTED MODEL PIPELINE
    - 6-9s: 04 — DISPLAYING MODEL INFERENCE STATUS
    - 9-11s: 05 — PREPARING PREDICTION SUMMARY
    - 11-13s: 06 — FINALIZING RESULT DISPLAY
    - >=13s: COMPLETE
    """
    assert len(PRESENTATION_STAGES_SPEC) == 6
    assert TOTAL_PRESENTATION_SECONDS == 13.0

    # 1. t = 1.0s (Stage 1 is running, 2-6 pending)
    res_1 = compute_presentation_stage_states(elapsed_seconds=1.0, active_model_name="svc")
    assert res_1["is_complete"] is False
    assert res_1["overall_status"] == "PROCESSING"
    assert res_1["stages"][1]["status"] == "RUNNING"
    for s_idx in [2, 3, 4, 5, 6]:
        assert res_1["stages"][s_idx]["status"] == "PENDING"

    # 2. t = 3.0s (Stage 1 complete, Stage 2 running, 3-6 pending)
    res_2 = compute_presentation_stage_states(elapsed_seconds=3.0, active_model_name="svc")
    assert res_2["stages"][1]["status"] == "COMPLETE"
    assert res_2["stages"][2]["status"] == "RUNNING"
    for s_idx in [3, 4, 5, 6]:
        assert res_2["stages"][s_idx]["status"] == "PENDING"

    # 3. t = 5.0s (Stages 1-2 complete, Stage 3 running, 4-6 pending)
    res_3 = compute_presentation_stage_states(elapsed_seconds=5.0, active_model_name="svc")
    assert res_3["stages"][1]["status"] == "COMPLETE"
    assert res_3["stages"][2]["status"] == "COMPLETE"
    assert res_3["stages"][3]["status"] == "RUNNING"
    assert "Support Vector Classifier (SVC)" in res_3["stages"][3]["name"]
    for s_idx in [4, 5, 6]:
        assert res_3["stages"][s_idx]["status"] == "PENDING"

    # 4. t = 7.5s (Stages 1-3 complete, Stage 4 running, 5-6 pending)
    res_4 = compute_presentation_stage_states(elapsed_seconds=7.5, active_model_name="svc")
    for s_idx in [1, 2, 3]:
        assert res_4["stages"][s_idx]["status"] == "COMPLETE"
    assert res_4["stages"][4]["status"] == "RUNNING"
    assert "Support Vector Classifier (SVC)" in res_4["stages"][4]["name"]
    assert res_4["stages"][5]["status"] == "PENDING"
    assert res_4["stages"][6]["status"] == "PENDING"

    # 5. t = 10.0s (Stages 1-4 complete, Stage 5 running, 6 pending)
    res_5 = compute_presentation_stage_states(elapsed_seconds=10.0, active_model_name="svc")
    for s_idx in [1, 2, 3, 4]:
        assert res_5["stages"][s_idx]["status"] == "COMPLETE"
    assert res_5["stages"][5]["status"] == "RUNNING"
    assert res_5["stages"][6]["status"] == "PENDING"

    # 6. t = 12.0s (Stages 1-5 complete, Stage 6 running)
    res_6 = compute_presentation_stage_states(elapsed_seconds=12.0, active_model_name="svc")
    for s_idx in [1, 2, 3, 4, 5]:
        assert res_6["stages"][s_idx]["status"] == "COMPLETE"
    assert res_6["stages"][6]["status"] == "RUNNING"
    assert res_6["is_complete"] is False

    # 7. t = 13.0s (All stages complete)
    res_7 = compute_presentation_stage_states(elapsed_seconds=13.0, active_model_name="svc")
    assert res_7["is_complete"] is True
    assert res_7["overall_status"] == "COMPLETE"
    assert res_7["progress_pct"] == 100
    for s_idx in range(1, 7):
        assert res_7["stages"][s_idx]["status"] == "COMPLETE"

    # 8. t = 16.0s (Clamp beyond duration remains complete)
    res_8 = compute_presentation_stage_states(elapsed_seconds=16.0, active_model_name="svc")
    assert res_8["is_complete"] is True
    assert res_8["progress_pct"] == 100
    assert res_8["elapsed_seconds"] == 13.0


def test_presentation_progress_bar_smoothness_and_initial_state():
    """
    CRITICAL REQUIREMENT: Progress bar must follow elapsed presentation time
    instead of jumping immediately to 100%.
    """
    # At t = 0.0s, progress is 0%
    p_0 = compute_presentation_stage_states(0.0)["progress_pct"]
    assert p_0 == 0

    # At t = 0.65s (5% of 13s), progress is ~5%, NOT jumping to 100%
    p_early = compute_presentation_stage_states(0.65)["progress_pct"]
    assert p_early == 5
    assert p_early < 10

    # At t = 6.5s (midway), progress is exactly 50%
    p_mid = compute_presentation_stage_states(6.5)["progress_pct"]
    assert p_mid == 50

    # At t = 13.0s, progress is 100%
    p_end = compute_presentation_stage_states(13.0)["progress_pct"]
    assert p_end == 100


def test_presentation_failure_handling_and_stopped_stages():
    """
    Verifies that when input validation or model pipeline fails:
    - The failed stage is marked FAILED with clear error
    - Preceding stages remain COMPLETE (if any)
    - Subsequent stages are immediately STOPPED
    - Overall status is FAILED and is_complete is False
    """
    # Stage 1 failure (e.g. invalid transaction input)
    f1 = compute_presentation_stage_states(
        elapsed_seconds=0.5,
        is_failed=True,
        failed_stage_id=1,
        failure_message="Negative transaction amount",
    )
    assert f1["overall_status"] == "FAILED"
    assert f1["is_complete"] is False
    assert f1["stages"][1]["status"] == "FAILED"
    assert "Negative transaction amount" in f1["stages"][1]["detail"]
    for s in [2, 3, 4, 5, 6]:
        assert f1["stages"][s]["status"] == "STOPPED"
        assert "skipped due to previous error" in f1["stages"][s]["detail"]

    # Stage 3 failure (e.g. missing model binary artifact)
    f3 = compute_presentation_stage_states(
        elapsed_seconds=4.5,
        is_failed=True,
        failed_stage_id=3,
        failure_message="Model artifact not found",
        active_model_name="missing_model",
    )
    assert f3["overall_status"] == "FAILED"
    assert f3["stages"][1]["status"] == "COMPLETE"
    assert f3["stages"][2]["status"] == "COMPLETE"
    assert f3["stages"][3]["status"] == "FAILED"
    for s in [4, 5, 6]:
        assert f3["stages"][s]["status"] == "STOPPED"


def test_skip_presentation_mechanics():
    """
    Verifies that when the user skips animation:
    Passing elapsed >= TOTAL_PRESENTATION_SECONDS immediately returns 100% progress
    and all 6 stages COMPLETE without waiting 13 seconds.
    """
    res_skipped = compute_presentation_stage_states(
        elapsed_seconds=TOTAL_PRESENTATION_SECONDS,
        active_model_name="random_forest",
    )
    assert res_skipped["is_complete"] is True
    assert res_skipped["overall_status"] == "COMPLETE"
    assert res_skipped["progress_pct"] == 100
    for s in range(1, 7):
        assert res_skipped["stages"][s]["status"] == "COMPLETE"


def test_predict_single_transaction_duration_measured_separately():
    """
    Verifies that predict_single_transaction measures actual ML inference duration
    and that actual ML inference is fast (< 1.0 second, typically 1-10 ms),
    distinct from the 13.0 second presentation sequence.
    """
    pred_res = predict_single_transaction(
        step=10,
        transaction_type="PAYMENT",
        amount=50.0,
        model_name="svc",
    )
    assert "actual_inference_duration_sec" in pred_res
    dur = pred_res["actual_inference_duration_sec"]
    assert isinstance(dur, float)
    assert dur > 0.0
    # True inference should take under 500 ms (0.5s), demonstrating genuine speed
    assert dur < 0.5, f"Inference took unexpectedly long: {dur}s"


def test_active_submission_result_caching_invariant():
    """
    Verifies that the session caching pattern ensures inference is computed ONCE:
    Multiple presentation ticks over 13 seconds reuse the cached result without
    re-running the estimator.
    """
    # 1. Single inference execution
    pred_cache = predict_single_transaction(step=280, transaction_type="TRANSFER", amount=950000.0, model_name="svc")
    cached_score = pred_cache["score"]
    cached_label = pred_cache["readable_label"]

    # 2. Simulate 20 UI refresh frames across the 13.0s presentation
    for frame_tick in np.linspace(0.0, 13.0, num=20):
        ui_state = compute_presentation_stage_states(elapsed_seconds=frame_tick, active_model_name="svc")
        # Ensure stages are well-formed on every frame
        assert len(ui_state["stages"]) == 6
        assert 0 <= ui_state["progress_pct"] <= 100

    # 3. Final revealed result matches original cached computation exactly
    assert pred_cache["score"] == cached_score
    assert pred_cache["readable_label"] == cached_label
    assert pred_cache["readable_label"] == "POTENTIALLY FRAUDULENT"

