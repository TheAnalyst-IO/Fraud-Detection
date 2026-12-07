"""
Smoke test to ensure app.py and Streamlit dependencies import cleanly without syntax or import errors.
"""

import sys
import importlib
from pathlib import Path


def test_app_imports_cleanly():
    """Verifies that app.py can be parsed and essential components imported."""
    root_path = Path(__file__).resolve().parent.parent
    if str(root_path) not in sys.path:
        sys.path.insert(0, str(root_path))

    # Verify that app module can be found and syntax is valid
    app_file = root_path / "app.py"
    assert app_file.exists()

    with open(app_file, "r", encoding="utf-8") as f:
        code_str = f.read()

    # Compile check
    compiled_code = compile(code_str, str(app_file), "exec")
    assert compiled_code is not None


def test_navigation_modules_two_only():
    """Confirms only 'Fraud Checker' and 'Model Performance' are in main navigation."""
    root_path = Path(__file__).resolve().parent.parent
    app_file = root_path / "app.py"
    with open(app_file, "r", encoding="utf-8") as f:
        code_str = f.read()

    # Confirms 2-module navigation
    assert 'options=["Fraud Checker", "Model Performance"]' in code_str or "options=['Fraud Checker', 'Model Performance']" in code_str

    # Confirms removed pages are not in navigation
    removed_pages = [
        "Dashboard Overview",
        "Data Explorer",
        "Single Prediction",
        "Batch CSV Analysis",
        "Project Information",
    ]
    for page in removed_pages:
        assert f'"{page}"' not in code_str
        assert f"'{page}'" not in code_str


def test_light_theme_configuration():
    """Confirms .streamlit/config.toml is configured with clean light design palette."""
    root_path = Path(__file__).resolve().parent.parent
    config_file = root_path / ".streamlit" / "config.toml"
    assert config_file.exists()

    with open(config_file, "r", encoding="utf-8") as f:
        config_str = f.read()

    assert 'backgroundColor = "#F8FAFC"' in config_str
    assert 'secondaryBackgroundColor = "#FFFFFF"' in config_str
    assert 'primaryColor = "#3B82F6"' in config_str
    assert 'textColor = "#0F172A"' in config_str


def test_real_world_fraud_example():
    """Confirms real-world fraud educational example, model visibility, and sample demo are present."""
    root_path = Path(__file__).resolve().parent.parent
    app_file = root_path / "app.py"
    with open(app_file, "r", encoding="utf-8") as f:
        code_str = f.read()

    # Title & Subtitle
    assert "See a Real-World Fraud Example" in code_str
    assert "Understand how a normal-looking payment can become a scam." in code_str

    # Story content
    assert "The Fake Buyer Scam" in code_str
    assert "Phone listed for sale" in code_str
    assert "Fake buyer contacts seller" in code_str
    assert "Seller unknowingly authorizes payment" in code_str
    assert "Money goes to fraudster" in code_str

    # Source citations
    assert "RBI BE(A)WARE" in code_str
    assert "BEAWARE07032022.pdf" in code_str
    assert "https://www.npci.org.in/what-we-do/upi/faqs" in code_str

    # Model capabilities section
    assert "What can our ML model see?" in code_str
    assert "The model checks" in code_str
    assert "The model does not know" in code_str

    # Sample transaction button
    assert "Try a Sample Transaction" in code_str
    assert "950000" in code_str
    assert "TRANSFER" in code_str
    assert "280" in code_str


def test_engine_console_and_stages_present():
    """Confirms animated FRAUD DETECTION ENGINE console, 6 stages, and 12-15s sequence features."""
    root_path = Path(__file__).resolve().parent.parent
    app_file = root_path / "app.py"
    with open(app_file, "r", encoding="utf-8") as f:
        code_str = f.read()

    # Console title & branding
    assert "FRAUD DETECTION ENGINE" in code_str

    # 12-15 second presentation imports and controls
    assert "PRESENTATION_STAGES_SPEC" in code_str
    assert "TOTAL_PRESENTATION_SECONDS" in code_str
    assert "compute_presentation_stage_states" in code_str
    assert "Skip animation and show result" in code_str

    # Unobtrusive demonstration notice & inference timing separation
    assert "Live inference with animated demonstration sequence." in code_str
    assert "Demo sequence:" in code_str
    assert "Actual ML inference:" in code_str

    # Terminal styling and animations
    assert "engine-console-scanline" in code_str
    assert "engine-console-card" in code_str
    assert "#080F1C" in code_str  # Deep navy background
    assert "#22D3EE" in code_str  # Cyan accent & scanning line
    assert "prefers-reduced-motion" in code_str

    # Model probability label and academic disclaimer
    assert ("Model probability estimate" in code_str or "Model-assigned probability estimate" in code_str)
    assert ("not calibrated for real-world fraud risk" in code_str or "not validated for real-world risk calibration" in code_str)
    assert "Academic prototype using synthetic transaction data. Predictions are not guarantees." in code_str


def test_console_and_result_html_generators():
    """Directly tests render_engine_console_html and render_result_reveal_card_html."""
    from app import render_engine_console_html, render_result_reveal_card_html
    from src.prediction import PRESENTATION_STAGES_SPEC, TOTAL_PRESENTATION_SECONDS

    # 6 presentation stages
    sample_stages = {
        s["id"]: {
            "id": s["id"],
            "name": s["name"],
            "status": "COMPLETE",
            "detail": s["detail"],
        }
        for s in PRESENTATION_STAGES_SPEC
    }

    console_html = render_engine_console_html(
        stages_data=sample_stages,
        active_model_name="Support Vector Classifier (SVC)",
        overall_status="COMPLETE",
        progress_pct=100,
        elapsed_sec=13.0,
        total_sec=TOTAL_PRESENTATION_SECONDS,
        infer_duration_sec=0.0035,
    )
    assert "FRAUD DETECTION ENGINE" in console_html
    assert "Support Vector Classifier (SVC)" in console_html
    assert "6 / 6 STAGES (100%)" in console_html
    assert "badge-complete" in console_html
    assert "13.0s / 13.0s" in console_html
    assert "3.50 ms" in console_html
    assert "Live inference with animated demonstration sequence." in console_html

    sample_result = {
        "is_fraud": False,
        "readable_label": "LIKELY LEGITIMATE",
        "model_display_name": "Support Vector Classifier (SVC)",
        "score": 0.0332,
        "model_assigned_score_pct": 3.32,
        "score_label": "Model probability estimate — not validated for real-world risk calibration",
        "score_explanation": "This percentage is an estimate produced by the model and is not a guarantee of the transaction's actual risk.",
        "plain_explanation": "The model did not flag this transaction at its current decision threshold. This does not guarantee that the transaction is safe.",
        "disclaimer": "Academic prototype using synthetic transaction data. Predictions are not guarantees.",
        "is_probability": True,
    }

    card_html = render_result_reveal_card_html(sample_result)
    assert "LIKELY LEGITIMATE" in card_html
    assert "Support Vector Classifier (SVC)" in card_html
    assert "3.32%" in card_html
    assert "Model probability estimate — not validated for real-world risk calibration" in card_html
    assert "Academic prototype using synthetic transaction data. Predictions are not guarantees." in card_html




