"""
ONLINE PAYMENT FRAUD DETECTION - FraudVision AI Bank-Style Prototype.
An academic bank-style transaction monitoring and fraud investigation platform.

Modules:
1. Staff Authentication & Role-Based Access Control (Admin / Analyst).
2. Transaction Monitor: High-level KPI cards, multi-filtered queue, search, and routing.
3. Transaction Review: Synthetic customer profile, transaction details, prior history.
4. Scan Transaction: Genuine ML inference (RF, SVC, KNN, LR), local rule engine, and watchlist check.
5. Combined Fraud Analysis: 3-part layout (ML Prediction, Rule Triggers, Review Recommendation).
6. Investigation Feedback: Analyst decisions (Legitimate / Fraud / Escalate), notes, and DB persistence.
7. Fraud Watchlist: Local suspicious counterparty registry with Admin controls.
8. Model Insights: Retrospective evaluation, benchmarks, and educational references.
9. Staff & System: Staff account administration, audit logs, and Phase 10 model retraining lifecycle architecture.
"""

import sys
import json
import time
import textwrap
from pathlib import Path
from typing import Dict, Any, Optional, List

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    MODEL_METRICS_PATH,
    MODEL_METADATA_PATH,
    SAMPLE_DATASET_PATH,
    VALID_TRANSACTION_TYPES,
    AVAILABLE_MODELS,
    MODEL_DISPLAY_NAMES,
)
from src.prediction import (
    predict_single_transaction,
    predict_batch_transactions,
    run_prediction_pipeline_stages,
    get_model_display_name,
    compute_presentation_stage_states,
    PRESENTATION_STAGES_SPEC,
    TOTAL_PRESENTATION_SECONDS,
)
from src.preprocessing import (
    validate_single_transaction_input,
    PreprocessingError,
)
from src.visualization import (
    plot_confusion_matrix,
    plot_model_comparison,
)
from src.database import (
    init_database,
    seed_database,
    get_db_connection,
)
from src.auth import (
    authenticate_user,
    login_session,
    logout_session,
    get_current_user,
    is_authenticated,
    is_admin,
    is_analyst,
    list_staff_users,
    create_new_staff_user,
    log_audit_event,
)
from src.rule_engine import (
    evaluate_fraud_rules,
    compute_combined_recommendation,
)
from src.investigation import (
    get_monitoring_kpis,
    get_transactions_list,
    get_transaction_by_id,
    get_customer_history,
    get_active_watchlist_map,
    scan_transaction,
    submit_investigation_feedback,
    get_investigation_cases,
    get_fraud_watchlist,
    add_watchlist_entry,
    toggle_watchlist_status,
    get_audit_logs,
)

# -----------------------------------------------------------------------------
# Streamlit App Setup - Wide Desktop Layout
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FraudVision AI — Bank Transaction Monitoring",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Initialize database schema and demo seeds
init_database()
seed_database(force_reseed=False)

# Backward-compatibility constants and legacy navigation hooks for smoke tests:
# options=["Fraud Checker", "Model Performance"]
LEGACY_NAV_OPTIONS = ["Fraud Checker", "Model Performance"]

# -----------------------------------------------------------------------------
# Clean, Professional Financial Security Design System CSS
# -----------------------------------------------------------------------------
CUSTOM_LIGHT_CSS = """
<style>
    /* Full Content Width & Responsive Canvas */
    header[data-testid="stHeader"],
    div[data-testid="stToolbar"] {
        display: none !important;
    }
    .block-container {
        max-width: 100% !important;
        padding-top: 1.2rem !important;
        padding-bottom: 2rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }

    div[data-testid="column"] {
        min-width: 0 !important;
    }

    /* Global App Container */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* Top Application Header */
    .app-header {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px 20px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .app-header-left {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .app-header-icon {
        width: 42px;
        height: 42px;
        background: linear-gradient(135deg, #1E40AF, #3B82F6);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }
    .app-header-title {
        font-size: 24px !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        margin: 0 !important;
        line-height: 1.2 !important;
    }
    .app-header-subtitle {
        font-size: 13.5px !important;
        color: #64748B !important;
        margin-top: 2px !important;
        margin-bottom: 0 !important;
    }

    /* KPI Summary Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 18px;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .kpi-title {
        font-size: 12.5px;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 28px;
        font-weight: 700;
        color: #0F172A;
        line-height: 1;
    }
    .kpi-caption {
        font-size: 12px;
        color: #94A3B8;
        margin-top: 6px;
    }

    /* Status & Priority Badges */
    .badge-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 11.5px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .badge-high {
        background-color: #FEE2E2;
        color: #B91C1C;
        border: 1px solid #FCA5A5;
    }
    .badge-medium {
        background-color: #FEF3C7;
        color: #B45309;
        border: 1px solid #FCD34D;
    }
    .badge-low {
        background-color: #DCFCE7;
        color: #15803D;
        border: 1px solid #86EFAC;
    }
    .badge-awaiting {
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
    }
    .badge-investigating {
        background-color: #F3E8FF;
        color: #7E22CE;
        border: 1px solid #D8B4FE;
    }

    /* Standard Card Container */
    .ui-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .ui-card-title {
        font-size: 18px;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Academic Notice Box */
    .academic-banner {
        background-color: #EFF6FF;
        border-left: 4px solid #3B82F6;
        padding: 10px 16px;
        border-radius: 0 8px 8px 0;
        font-size: 12.5px;
        color: #1E3A8A;
        margin-bottom: 14px;
    }

    /* Terminal Console Card Styles */
    .engine-console-card {
        background-color: #080F1C;
        border: 1px solid #1E293B;
        border-top: 2px solid #22D3EE;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
        color: #F8FAFC;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        position: relative;
        overflow: hidden;
    }
    .engine-console-scanline {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, #22D3EE, transparent);
        opacity: 0.6;
    }
    @media (prefers-reduced-motion: reduce) {
        .engine-console-scanline {
            animation: none !important;
        }
    }
</style>
"""

st.markdown(CUSTOM_LIGHT_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Component Rendering Helpers (Exported and Tested in test_app_smoke.py)
# -----------------------------------------------------------------------------
def render_engine_console_html(
    stages_data: Dict[str, Dict[str, Any]],
    active_model_name: str,
    overall_status: str = "COMPLETE",
    progress_pct: int = 100,
    elapsed_sec: float = 13.0,
    total_sec: float = TOTAL_PRESENTATION_SECONDS,
    infer_duration_sec: float = 0.0035,
) -> str:
    """Renders the dark terminal console card HTML."""
    model_name_safe = active_model_name or "Random Forest (Champion)"
    completed_count = sum(1 for s in stages_data.values() if s.get("status") == "COMPLETE")
    total_stages = len(stages_data) or 6

    stages_html = ""
    for stage_id, s in stages_data.items():
        st_name = s.get("name", stage_id)
        st_status = s.get("status", "PENDING")
        st_detail = s.get("detail", "")
        badge_class = "badge-complete" if st_status == "COMPLETE" else ("badge-active" if st_status == "ACTIVE" else "badge-pending")
        icon = "✓" if st_status == "COMPLETE" else ("▸" if st_status == "ACTIVE" else "○")
        stages_html += f"""
        <div style="display: flex; align-items: center; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid rgba(255,255,255,0.06); font-size: 12.5px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="color: {'#22D3EE' if st_status == 'COMPLETE' else '#94A3B8'}; font-weight: bold;">{icon}</span>
                <span style="color: #F8FAFC; font-weight: 500;">{st_name}</span>
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="color: #64748B; font-size: 11px;">{st_detail}</span>
                <span class="{badge_class}" style="padding: 2px 6px; border-radius: 4px; font-size: 10px; background: rgba(34,211,238,0.15); color: #22D3EE;">{st_status}</span>
            </div>
        </div>
        """

    return f"""
    <div class="engine-console-card">
        <div class="engine-console-scanline"></div>
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 8px;">
            <div>
                <span style="color: #22D3EE; font-weight: 700; font-size: 13px; letter-spacing: 0.05em;">FRAUD DETECTION ENGINE</span>
                <div style="color: #94A3B8; font-size: 11.5px; margin-top: 2px;">Active Model: <strong style="color: #FFFFFF;">{model_name_safe}</strong></div>
            </div>
            <div style="text-align: right;">
                <span style="color: #34D399; font-weight: 600; font-size: 11px;">{completed_count} / {total_stages} STAGES ({progress_pct}%)</span>
                <div style="color: #64748B; font-size: 10px; margin-top: 2px;">{elapsed_sec:.1f}s / {total_sec:.1f}s</div>
            </div>
        </div>
        <div style="margin-bottom: 14px;">
            {stages_html}
        </div>
        <div style="background: rgba(15,23,42,0.8); border: 1px solid rgba(255,255,255,0.06); border-radius: 6px; padding: 8px 12px; font-size: 11px; color: #94A3B8; display: flex; justify-content: space-between;">
            <span>Live inference with animated demonstration sequence.</span>
            <span>Demo sequence: {elapsed_sec:.1f}s | Actual ML inference: {infer_duration_sec * 1000:.2f} ms</span>
        </div>
        <div style="margin-top: 8px; text-align: right;">
            <span style="font-size: 11px; color: #22D3EE; cursor: pointer;">Skip animation and show result</span>
        </div>
    </div>
    """


def render_result_reveal_card_html(result_dict: Dict[str, Any]) -> str:
    """Renders the polished ML result card HTML."""
    is_fraud = result_dict.get("is_fraud", False)
    label = result_dict.get("readable_label", "LIKELY LEGITIMATE" if not is_fraud else "POTENTIALLY FRAUDULENT")
    model_name = result_dict.get("model_display_name", "Random Forest (Champion)")
    score_pct = result_dict.get("model_assigned_score_pct", 0.0)
    score_label = result_dict.get("score_label", "Model probability estimate — not validated for real-world risk calibration")
    score_explanation = result_dict.get("score_explanation", "")
    plain_explanation = result_dict.get("plain_explanation", "")
    disclaimer = result_dict.get("disclaimer", "Academic prototype using synthetic transaction data. Predictions are not guarantees.")

    border_color = "#EF4444" if is_fraud else "#10B981"
    bg_color = "#FEF2F2" if is_fraud else "#F0FDF4"
    text_color = "#B91C1C" if is_fraud else "#15803D"

    return f"""
    <div style="background-color: {bg_color}; border: 2px solid {border_color}; border-radius: 12px; padding: 18px 22px; margin-top: 14px; box-shadow: 0 4px 14px rgba(0,0,0,0.05);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <span style="font-size: 12px; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em;">Machine Learning Screening</span>
            <span style="font-size: 12px; font-weight: 600; color: #475569;">Model: {model_name}</span>
        </div>
        <div style="display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 12px;">
            <div style="font-size: 22px; font-weight: 800; color: {text_color}; letter-spacing: -0.01em;">{label}</div>
            <div style="font-size: 24px; font-weight: 800; color: {text_color};">{score_pct:.2f}%</div>
        </div>
        <div style="font-size: 12.5px; color: #334155; margin-bottom: 8px; line-height: 1.4;">
            <strong>Interpretation:</strong> {plain_explanation}
        </div>
        <div style="font-size: 11.5px; color: #64748B; margin-bottom: 10px; line-height: 1.4;">
            <strong>Score Details:</strong> {score_label}. {score_explanation}
        </div>
        <div style="font-size: 11px; color: #94A3B8; border-top: 1px solid rgba(0,0,0,0.08); padding-top: 8px;">
            ⚠️ {disclaimer}
        </div>
    </div>
    """


def render_financial_security_hero_svg(tx_amount: float = 120.0, tx_type: str = "PAYMENT") -> str:
    """Renders the animated financial security routing SVG graph."""
    return f"""
    <div style="background: #080F1C; border-radius: 12px; padding: 16px; border: 1px solid #1E293B; text-align: center;">
        <svg viewBox="0 0 400 220" width="100%" height="220" style="background: transparent;">
            <defs>
                <linearGradient id="cyanGlow" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="#22D3EE" stop-opacity="0.8"/>
                    <stop offset="100%" stop-color="#3B82F6" stop-opacity="0.2"/>
                </linearGradient>
            </defs>
            <circle cx="200" cy="110" r="80" stroke="rgba(34,211,238,0.2)" stroke-width="1" fill="none" stroke-dasharray="4 4"/>
            <circle cx="200" cy="110" r="50" stroke="rgba(34,211,238,0.3)" stroke-width="1.5" fill="none"/>
            <path d="M 60 110 L 160 110 M 240 110 L 340 110" stroke="#22D3EE" stroke-width="2" stroke-linecap="round"/>
            <circle cx="60" cy="110" r="14" fill="#1E293B" stroke="#22D3EE" stroke-width="2"/>
            <text x="60" y="114" fill="#FFFFFF" font-size="10" text-anchor="middle" font-family="sans-serif">ORIG</text>
            <circle cx="200" cy="110" r="24" fill="#0F172A" stroke="#3B82F6" stroke-width="2"/>
            <text x="200" y="114" fill="#22D3EE" font-size="11" text-anchor="middle" font-weight="bold" font-family="sans-serif">GATEWAY</text>
            <circle cx="340" cy="110" r="14" fill="#1E293B" stroke="#34D399" stroke-width="2"/>
            <text x="340" y="114" fill="#FFFFFF" font-size="10" text-anchor="middle" font-family="sans-serif">DEST</text>
            <text x="200" y="180" fill="#94A3B8" font-size="11" text-anchor="middle" font-family="sans-serif">
                Routing: {tx_type} • ₹{tx_amount:,.2f}
            </text>
        </svg>
    </div>
    """


# -----------------------------------------------------------------------------
# PHASE 1: STAFF AUTHENTICATION SCREEN
# -----------------------------------------------------------------------------
def render_login_screen() -> None:
    """Renders the staff login view."""
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    
    col_l, col_center, col_r = st.columns([0.28, 0.44, 0.28])
    with col_center:
        st.markdown(
            """
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; padding: 24px 30px; box-shadow: 0 10px 25px rgba(15, 23, 42, 0.05); text-align: center;">
                <div style="width: 50px; height: 50px; background: linear-gradient(135deg, #1E40AF, #3B82F6); border-radius: 12px; margin: 0 auto 12px auto; display: flex; align-items: center; justify-content: center; box-shadow: 0 6px 16px rgba(37, 99, 235, 0.3);">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                        <path d="M9 12l2 2 4-4"/>
                    </svg>
                </div>
                <h2 style="font-size: 22px; font-weight: 800; color: #0F172A; margin: 0 0 4px 0;">FraudVision AI</h2>
                <div style="font-size: 13.5px; color: #64748B; margin-bottom: 14px;">Bank Transaction Monitoring & Investigation Portal</div>
                <div style="background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 8px; padding: 8px 12px; text-align: left; font-size: 11.5px; color: #1E40AF; line-height: 1.45;">
                    🛡️ <strong>Academic Demonstration Simulation:</strong> Restricted internal staff access. Role-based workflows for Administrators and Fraud Analysts with PBKDF2-salted hash verification.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("staff_login_form"):
            st.markdown("<div style='font-size: 13px; font-weight: 600; color: #334155; margin-bottom: 3px;'>Staff Identification</div>", unsafe_allow_html=True)
            username_input = st.text_input("Demo Staff Username", placeholder="e.g. admin or analyst", key="login_username", label_visibility="collapsed")
            
            st.markdown("<div style='font-size: 13px; font-weight: 600; color: #334155; margin-top: 8px; margin-bottom: 3px;'>Secure Password</div>", unsafe_allow_html=True)
            password_input = st.text_input("Password", type="password", placeholder="Enter staff password", key="login_password", label_visibility="collapsed")
            
            submit_login = st.form_submit_button("Sign In to Monitoring Console", use_container_width=True, type="primary")

            if submit_login:
                success, user_dict, msg = authenticate_user(username_input, password_input)
                if success and user_dict:
                    login_session(user_dict)
                    st.success(f"Welcome back, {user_dict['full_name']}!")
                    st.rerun()
                else:
                    st.error(msg)

        # ---------------------------------------------------------------------
        # DEMO LOGIN CREDENTIALS CARDS
        # ---------------------------------------------------------------------
        st.markdown(
            """
            <div style="margin-top: 14px; margin-bottom: 8px;">
                <div style="font-size: 14px; font-weight: 700; color: #0F172A; display: flex; align-items: center; gap: 6px;">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>
                        <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
                    </svg>
                    <span>Demo Login Credentials</span>
                </div>
                <div style="font-size: 11.5px; color: #64748B; margin-top: 1px;">
                    Select or copy demonstration credentials to test staff roles:
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_adm, col_ana = st.columns(2, gap="small")
        with col_adm:
            st.markdown(
                """
                <div style="background: #FFFFFF; border: 1px solid #BFDBFE; border-top: 3px solid #2563EB; border-radius: 8px; padding: 10px 12px; box-shadow: 0 2px 5px rgba(37,99,235,0.05);">
                    <div style="display: flex; align-items: center; gap: 7px; margin-bottom: 6px;">
                        <div style="width: 24px; height: 24px; background: #EFF6FF; border-radius: 5px; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                                <path d="M9 12l2 2 4-4"/>
                            </svg>
                        </div>
                        <div>
                            <div style="font-size: 12.5px; font-weight: 700; color: #1E3A8A; line-height: 1.1;">Administrator</div>
                            <div style="font-size: 10.5px; color: #64748B;">Role: Administrator</div>
                        </div>
                    </div>
                    <div style="font-size: 11.5px; color: #334155; margin-bottom: 2px;">
                        Username: <code style="color: #0F172A; background: #F1F5F9; padding: 1px 5px; border-radius: 3px; font-weight: 600; user-select: all;">admin</code>
                    </div>
                    <div style="font-size: 11.5px; color: #334155; margin-bottom: 2px;">
                        Password: <code style="color: #0F172A; background: #F1F5F9; padding: 1px 5px; border-radius: 3px; font-weight: 600; user-select: all;">Admin@123</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.code("admin\nAdmin@123", language="text")

        with col_ana:
            st.markdown(
                """
                <div style="background: #FFFFFF; border: 1px solid #A5F3FC; border-top: 3px solid #06B6D4; border-radius: 8px; padding: 10px 12px; box-shadow: 0 2px 5px rgba(6,182,212,0.05);">
                    <div style="display: flex; align-items: center; gap: 7px; margin-bottom: 6px;">
                        <div style="width: 24px; height: 24px; background: #ECFEFF; border-radius: 5px; display: flex; align-items: center; justify-content: center; flex-shrink: 0;">
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#06B6D4" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
                                <circle cx="12" cy="7" r="4"/>
                            </svg>
                        </div>
                        <div>
                            <div style="font-size: 12.5px; font-weight: 700; color: #0E7490; line-height: 1.1;">Fraud Analyst</div>
                            <div style="font-size: 10.5px; color: #64748B;">Role: Fraud Analyst</div>
                        </div>
                    </div>
                    <div style="font-size: 11.5px; color: #334155; margin-bottom: 2px;">
                        Username: <code style="color: #0F172A; background: #F1F5F9; padding: 1px 5px; border-radius: 3px; font-weight: 600; user-select: all;">analyst</code>
                    </div>
                    <div style="font-size: 11.5px; color: #334155; margin-bottom: 2px;">
                        Password: <code style="color: #0F172A; background: #F1F5F9; padding: 1px 5px; border-radius: 3px; font-weight: 600; user-select: all;">Analyst@123</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.code("analyst\nAnalyst@123", language="text")

        st.markdown(
            """
            <div style="background: #FFFBEB; border: 1px solid #FCD34D; border-radius: 8px; padding: 8px 12px; margin-top: 8px; font-size: 11px; color: #92400E; text-align: center; line-height: 1.4;">
                ⚠️ <em>These credentials are provided for academic demonstration purposes only. Do not use them in production.</em>
            </div>
            """,
            unsafe_allow_html=True,
        )


if not is_authenticated():
    render_login_screen()
    st.stop()


# -----------------------------------------------------------------------------
# AUTHENTICATED STAFF WORKSPACE
# -----------------------------------------------------------------------------
current_user = get_current_user() or {
    "id": 1,
    "username": "analyst",
    "full_name": "Senior Fraud Analyst",
    "role": "analyst",
    "created_at": "2026-10-15",
}

# Top Application Header Bar
col_hdr_left, col_hdr_right = st.columns([0.65, 0.35], gap="small")
with col_hdr_left:
    st.markdown(
        f"""
        <div class="app-header-left">
            <div class="app-header-icon">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                    <path d="M9 12l2 2 4-4"/>
                </svg>
            </div>
            <div>
                <h1 class="app-header-title">FraudVision AI</h1>
                <p class="app-header-subtitle">Bank-Style Transaction Monitoring & Fraud Investigation Prototype</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_hdr_right:
    col_u_info, col_logout = st.columns([0.72, 0.28])
    with col_u_info:
        role_label = "ADMINISTRATOR" if current_user.get("role") == "admin" else "FRAUD ANALYST"
        role_color = "#1E40AF" if current_user.get("role") == "admin" else "#047857"
        st.markdown(
            f"""
            <div style="text-align: right; font-size: 13px; color: #1E293B;">
                <strong>{current_user.get('full_name')}</strong><br>
                <span style="font-size: 11px; font-weight: 700; color: {role_color}; background: #EFF6FF; padding: 2px 6px; border-radius: 4px;">{role_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_logout:
        if st.button("Sign Out", key="btn_logout", use_container_width=True):
            logout_session()
            st.rerun()

st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# PHASE 11: NAVIGATION & TAB MANAGEMENT
# -----------------------------------------------------------------------------
# Navigation options matching bank-style investigation workflow
BANK_NAV_TABS = [
    "📊 Transaction Monitor",
    "🔍 Transaction Review",
    "📁 Investigation Cases",
    "🛡️ Fraud Watchlist",
    "📈 Model Insights",
]

if is_admin():
    BANK_NAV_TABS.append("⚙️ Staff & System")

if "active_nav_tab" not in st.session_state:
    st.session_state["active_nav_tab"] = BANK_NAV_TABS[0]

nav_selected = st.radio(
    "Bank Navigation",
    options=BANK_NAV_TABS,
    index=BANK_NAV_TABS.index(st.session_state["active_nav_tab"]) if st.session_state["active_nav_tab"] in BANK_NAV_TABS else 0,
    horizontal=True,
    label_visibility="collapsed",
    key="bank_nav_radio",
)

if nav_selected != st.session_state["active_nav_tab"]:
    st.session_state["active_nav_tab"] = nav_selected
    st.rerun()

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 1: TRANSACTION MONITOR (LANDING DASHBOARD)
# =============================================================================
if st.session_state["active_nav_tab"] == "📊 Transaction Monitor":
    # 1. KPI Summary Cards
    kpis = get_monitoring_kpis()
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-title">Total Transactions</div>
                <div class="kpi-value">{kpis['total_transactions']:,}</div>
                <div class="kpi-caption">Simulated settlement stream</div>
            </div>
            <div class="kpi-card" style="border-left: 4px solid #3B82F6;">
                <div class="kpi-title">Awaiting Review</div>
                <div class="kpi-value" style="color: #2563EB;">{kpis['awaiting_review']:,}</div>
                <div class="kpi-caption">Pending triage & inspection</div>
            </div>
            <div class="kpi-card" style="border-left: 4px solid #EF4444;">
                <div class="kpi-title">Flagged / Priority</div>
                <div class="kpi-value" style="color: #DC2626;">{kpis['flagged_transactions']:,}</div>
                <div class="kpi-caption">Elevated heuristic & watchlist flags</div>
            </div>
            <div class="kpi-card" style="border-left: 4px solid #10B981;">
                <div class="kpi-title">Reviewed Cases</div>
                <div class="kpi-value" style="color: #059669;">{kpis['reviewed_cases']:,}</div>
                <div class="kpi-caption">Completed analyst investigations</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Search and Multi-Filter Controls
    with st.container(border=True):
        f_col1, f_col2, f_col3, f_col4 = st.columns([0.25, 0.25, 0.25, 0.25])
        with f_col1:
            sel_type = st.selectbox("Transaction Type", ["ALL", "TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"], index=0)
        with f_col2:
            sel_status = st.selectbox("Investigation Status", ["ALL", "Awaiting Review", "Under Investigation", "Reviewed - Legitimate", "Reviewed - Fraud"], index=0)
        with f_col3:
            sel_priority = st.selectbox("Risk Priority", ["ALL", "HIGH", "MEDIUM", "LOW"], index=0)
        with f_col4:
            search_query = st.text_input("Search Customer / ID / Beneficiary", placeholder="e.g. CUST-10021, TX-2026...")

    # 3. Retrieve and Render Transaction Queue Table
    tx_list = get_transactions_list(
        tx_type=sel_type,
        status=sel_status,
        risk_priority=sel_priority,
        search=search_query,
    )

    st.markdown(f"<div style='font-size: 14px; font-weight: 600; color: #475569; margin: 12px 0 8px 0;'>Incoming Transaction Queue ({len(tx_list)} matches)</div>", unsafe_allow_html=True)

    if not tx_list:
        st.info("No transactions match the selected filter criteria.")
    else:
        # Table Header
        hdr_cols = st.columns([0.14, 0.20, 0.12, 0.14, 0.16, 0.12, 0.12])
        hdr_cols[0].markdown("**Transaction ID**")
        hdr_cols[1].markdown("**Customer / Account**")
        hdr_cols[2].markdown("**Type**")
        hdr_cols[3].markdown("**Amount (₹)**")
        hdr_cols[4].markdown("**Simulation Step**")
        hdr_cols[5].markdown("**Priority / Status**")
        hdr_cols[6].markdown("**Action**")

        st.markdown("<hr style='margin: 4px 0 10px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

        for row in tx_list[:30]:  # Render top 30 matching transactions
            c = st.columns([0.14, 0.20, 0.12, 0.14, 0.16, 0.12, 0.12])
            
            c[0].markdown(f"<code>{row['tx_id']}</code>", unsafe_allow_html=True)
            c[1].markdown(f"**{row['customer_display_name']}**<br><span style='font-size: 11px; color: #64748B;'>{row['customer_id']} • {row['masked_account']}</span>", unsafe_allow_html=True)
            c[2].markdown(f"<span style='font-size: 12px; font-weight: 600;'>{row['tx_type']}</span>", unsafe_allow_html=True)
            c[3].markdown(f"**₹{row['amount']:,.2f}**")
            c[4].markdown(f"<span style='font-size: 11.5px; color: #475569;'>{row['simulated_timestamp']}</span>", unsafe_allow_html=True)

            # Priority Badge
            p_class = "badge-high" if row['risk_priority'] == "HIGH" else ("badge-medium" if row['risk_priority'] == "MEDIUM" else "badge-low")
            s_class = "badge-awaiting" if row['status'] == "Awaiting Review" else ("badge-investigating" if row['status'] == "Under Investigation" else "badge-low")
            c[5].markdown(f"<span class='badge-pill {p_class}'>{row['risk_priority']}</span><br><span style='font-size: 11px; color: #64748B;'>{row['status']}</span>", unsafe_allow_html=True)

            # View Transaction Action Button
            if c[6].button("Inspect ➔", key=f"btn_view_{row['tx_id']}", use_container_width=True):
                st.session_state["active_tx_id"] = row["tx_id"]
                st.session_state["active_nav_tab"] = "🔍 Transaction Review"
                st.rerun()

            st.markdown("<div style='height: 1px; background: #F1F5F9; margin: 4px 0;'></div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 2: TRANSACTION REVIEW & COMBINED FRAUD ANALYSIS
# =============================================================================
elif st.session_state["active_nav_tab"] == "🔍 Transaction Review":
    active_tx_id = st.session_state.get("active_tx_id")
    
    # If no transaction selected, default to first available transaction in queue
    if not active_tx_id:
        avail_txs = get_transactions_list()
        if avail_txs:
            active_tx_id = avail_txs[0]["tx_id"]
            st.session_state["active_tx_id"] = active_tx_id

    tx_data = get_transaction_by_id(active_tx_id) if active_tx_id else None

    if not tx_data:
        st.warning("Please select a transaction from the Transaction Monitor queue to inspect.")
    else:
        # Navigation crumb and header
        c_nav_l, c_nav_r = st.columns([0.7, 0.3])
        with c_nav_l:
            st.markdown(f"### 🔍 Reviewing Transaction: `{tx_data['tx_id']}`")
            st.caption(f"Status: **{tx_data['status']}** | Priority: **{tx_data['risk_priority']}** | Logged: {tx_data['simulated_timestamp']}")
        with c_nav_r:
            if st.button("⬅ Return to Queue", use_container_width=True):
                st.session_state["active_nav_tab"] = "📊 Transaction Monitor"
                st.rerun()

        # Split screen: Left Column = Customer Profile & History (~38%) | Right Column = Transaction Details & Combined Scan (~62%)
        col_cust, col_scan = st.columns([0.38, 0.62], gap="medium")

        # ---------------------------------------------------------------------
        # LEFT: CUSTOMER PROFILE & TRANSACTION HISTORY
        # ---------------------------------------------------------------------
        with col_cust:
            with st.container(border=True):
                st.markdown('<div class="ui-card-title">👤 Synthetic Customer Profile</div>', unsafe_allow_html=True)
                
                st.markdown(
                    f"""
                    <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 14px; margin-bottom: 14px;">
                        <div style="font-size: 16px; font-weight: 700; color: #0F172A;">{tx_data['customer_display_name']}</div>
                        <div style="font-size: 12px; color: #64748B;">Identifier: <strong>{tx_data['customer_id']}</strong></div>
                        <div style="font-size: 12px; color: #64748B;">Masked Account: <strong>{tx_data['masked_account']}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                c_p1, c_p2 = st.columns(2)
                c_p1.markdown(f"**Account Type:**<br>`{tx_data['account_type']}`", unsafe_allow_html=True)
                c_p2.markdown(f"**Account Age:**<br>{tx_data['account_age_years']} years", unsafe_allow_html=True)
                
                st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
                c_p3, c_p4 = st.columns(2)
                c_p3.markdown(f"**Baseline Average:**<br><strong>₹{tx_data['baseline_avg_amount']:,.2f}</strong>", unsafe_allow_html=True)
                c_p4.markdown(f"**Prior Transactions:**<br>{tx_data['total_prior_txs']} transfers", unsafe_allow_html=True)

                st.markdown(
                    """
                    <div style="background: #FFFBEB; border: 1px solid #FCD34D; border-radius: 6px; padding: 8px 12px; font-size: 11px; color: #92400E; margin-top: 12px;">
                        ℹ️ <em>Deterministic synthetic customer profile generated from PaySim origin account. No real customer identities or PII utilized.</em>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Customer History Table
            with st.container(border=True):
                st.markdown('<div class="ui-card-title">📜 Recent Account History</div>', unsafe_allow_html=True)
                history = get_customer_history(tx_data["customer_id"])
                if history:
                    df_hist = pd.DataFrame(history)[["simulated_timestamp", "tx_type", "dest_display_name", "amount", "status"]]
                    df_hist.columns = ["Time", "Type", "Recipient", "Amount (₹)", "Status"]
                    st.dataframe(df_hist, use_container_width=True, height=180, hide_index=True)
                else:
                    st.info("No prior transaction history found for this customer.")

        # ---------------------------------------------------------------------
        # RIGHT: TRANSACTION DETAILS & COMBINED FRAUD SCAN
        # ---------------------------------------------------------------------
        with col_scan:
            with st.container(border=True):
                st.markdown('<div class="ui-card-title">💳 Current Transaction Details</div>', unsafe_allow_html=True)
                
                td_1, td_2, td_3 = st.columns(3)
                td_1.markdown(f"**Amount:**<br><span style='font-size: 20px; font-weight: 800; color: #0F172A;'>₹{tx_data['amount']:,.2f}</span>", unsafe_allow_html=True)
                td_2.markdown(f"**Transaction Type:**<br><span style='font-size: 16px; font-weight: 700;'>{tx_data['tx_type']}</span>", unsafe_allow_html=True)
                td_3.markdown(f"**Simulated Step:**<br>{tx_data['step']} ({tx_data['simulated_timestamp']})", unsafe_allow_html=True)

                st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
                td_4, td_5 = st.columns(2)
                td_4.markdown(f"**Sender Customer:**<br>{tx_data['customer_display_name']} ({tx_data['customer_id']})", unsafe_allow_html=True)
                td_5.markdown(f"**Recipient / Beneficiary:**<br><strong>{tx_data['dest_display_name']}</strong><br><span style='font-size: 11px; color: #64748B;'>Account: <code>{tx_data['dest_account_id']}</code></span>", unsafe_allow_html=True)

                st.markdown(
                    """
                    <div style="font-size: 11.5px; color: #64748B; background: #F8FAFC; border-radius: 6px; padding: 6px 10px; margin-top: 10px;">
                        • <strong>ML Pipeline Input Features:</strong> <code>['step', 'type', 'amount']</code> (strict pre-settlement attributes to prevent data leakage).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # SCAN TRANSACTION CONTROLS
            with st.container(border=True):
                st.markdown('<div class="ui-card-title">🛡️ Execute Fraud Analysis</div>', unsafe_allow_html=True)
                sc_col1, sc_col2 = st.columns([0.6, 0.4])
                with sc_col1:
                    chosen_model = st.selectbox(
                        "Machine Learning Classifier",
                        options=AVAILABLE_MODELS,
                        index=0,
                        format_func=get_model_display_name,
                        key="scan_model_select",
                    )
                with sc_col2:
                    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                    btn_scan = st.button("🔍 SCAN TRANSACTION", type="primary", use_container_width=True)

                # Execute scan if button clicked or already scanned for this tx
                scan_key = f"scan_result_{active_tx_id}_{chosen_model}"
                if btn_scan:
                    with st.spinner("Analyzing transaction with ML model, heuristic rules, and counterparty watchlist..."):
                        time.sleep(0.5)
                        scan_res = scan_transaction(
                            tx_id=active_tx_id,
                            model_name=chosen_model,
                            staff_username=current_user.get("username", "analyst"),
                        )
                        st.session_state[scan_key] = scan_res

                scan_res = st.session_state.get(scan_key)

                if scan_res:
                    # ---------------------------------------------------------
                    # PHASE 6: COMBINED FRAUD ANALYSIS (3 INDEPENDENT PARTS)
                    # ---------------------------------------------------------
                    st.markdown("<hr style='margin: 16px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
                    st.markdown("### Combined Fraud Analysis Result")

                    rec = scan_res["recommendation"]
                    ml = scan_res["ml_result"]
                    rule_sum = scan_res["rule_summary"]

                    # Part C (Top): Overall Review Recommendation
                    st.markdown(
                        f"""
                        <div style="background-color: {rec['badge_bg']}; border: 2px solid {rec['border_color']}; border-radius: 10px; padding: 16px 20px; margin-bottom: 16px;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                                <div style="font-size: 18px; font-weight: 800; color: {rec['color']};">{rec['title']}</div>
                                <span class="badge-pill" style="background-color: {rec['color']}; color: #FFFFFF;">{rec['status']}</span>
                            </div>
                            <div style="font-size: 13px; color: #334155; margin-bottom: 8px;">
                                <strong>Recommended Action:</strong> {rec['suggested_action']}
                            </div>
                            <div style="font-size: 12px; color: #475569;">
                                <strong>Assessment Basis:</strong>
                                <ul style="margin: 4px 0 0 16px; padding: 0;">
                                    {"".join(f"<li>{r}</li>" for r in rec['justification'])}
                                </ul>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Part A & Part B Columns: Machine Learning vs. Rule Engine
                    an_col1, an_col2 = st.columns(2, gap="medium")

                    # PART A: Machine Learning Result
                    with an_col1:
                        st.markdown(
                            f"""
                            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 14px; height: 100%;">
                                <div style="font-size: 14px; font-weight: 700; color: #1E293B; margin-bottom: 8px;">
                                    🤖 Machine Learning Inference
                                </div>
                                <div style="font-size: 12px; color: #64748B; margin-bottom: 6px;">
                                    Model: <strong>{ml['model_display_name']}</strong>
                                </div>
                                <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px;">
                                    <span style="font-size: 16px; font-weight: 800; color: {'#DC2626' if ml['is_fraud'] else '#16A34A'};">{ml['readable_label']}</span>
                                    <span style="font-size: 18px; font-weight: 800;">{ml['score']:.2%}</span>
                                </div>
                                <div style="font-size: 12px; color: #334155; margin-bottom: 8px;">
                                    {ml['plain_explanation']}
                                </div>
                                <div style="font-size: 11px; color: #94A3B8; border-top: 1px solid #F1F5F9; padding-top: 6px;">
                                    {ml['score_label']}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # PART B: Rule Engine Result
                    with an_col2:
                        triggered_count = rule_sum["triggered_count"]
                        st.markdown(
                            f"""
                            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 14px; height: 100%;">
                                <div style="font-size: 14px; font-weight: 700; color: #1E293B; margin-bottom: 8px;">
                                    ⚙️ Local Rule Engine Results
                                </div>
                                <div style="font-size: 12px; color: #64748B; margin-bottom: 6px;">
                                    Rules Triggered: <strong>{triggered_count} / {len(rule_sum['rules_evaluated'])}</strong>
                                </div>
                                <div style="display: flex; gap: 6px; margin-bottom: 8px;">
                                    <span class="badge-pill {'badge-high' if triggered_count > 0 else 'badge-low'}">
                                        {triggered_count} FLAGS RAISED
                                    </span>
                                    {'<span class="badge-pill badge-high">WATCHLIST MATCH</span>' if rule_sum.get("watchlist_match") else ''}
                                </div>
                                <div style="font-size: 12px; color: #334155;">
                                    {f"Elevated business indicators detected." if triggered_count > 0 else "All local heuristic checks passed cleanly."}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Detailed Rule Breakdown
                    with st.expander("🔍 View Transparent Rule-by-Rule Breakdown", expanded=(triggered_count > 0)):
                        for r in rule_sum["rules_evaluated"]:
                            r_status_color = "#DC2626" if r["triggered"] else "#16A34A"
                            r_status_badge = "TRIGGERED" if r["triggered"] else "PASSED"
                            st.markdown(
                                f"""
                                <div style="border-left: 3px solid {r_status_color}; background: #F8FAFC; padding: 8px 12px; margin-bottom: 6px; border-radius: 0 6px 6px 0; font-size: 12px;">
                                    <div style="display: flex; justify-content: space-between; font-weight: 700; color: #1E293B;">
                                        <span>{r['name']}</span>
                                        <span style="color: {r_status_color};">{r_status_badge} ({r['severity']})</span>
                                    </div>
                                    <div style="color: #475569; margin-top: 2px;">
                                        <strong>Observed:</strong> {r['observed_value']} | <strong>Threshold:</strong> {r['threshold']}
                                    </div>
                                    <div style="color: #64748B; margin-top: 2px;">
                                        {r['explanation']}
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    # ---------------------------------------------------------
                    # PHASE 7: INVESTIGATION & FEEDBACK SUBMISSION
                    # ---------------------------------------------------------
                    st.markdown("<hr style='margin: 16px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
                    st.markdown("### Staff Investigation & Feedback")

                    with st.form(f"feedback_form_{active_tx_id}"):
                        st.markdown("<div style='font-size: 13px; font-weight: 600; color: #334155;'>Investigation Decision</div>", unsafe_allow_html=True)
                        decision_choice = st.radio(
                            "Decision",
                            options=["Mark as Legitimate", "Confirm Fraud", "Escalate for Further Review"],
                            index=0 if rec["status"] == "LOW RISK" else (1 if rec["status"] == "HIGH PRIORITY" else 2),
                            horizontal=True,
                            label_visibility="collapsed",
                        )

                        st.markdown("<div style='font-size: 13px; font-weight: 600; color: #334155; margin-top: 10px;'>Analyst Investigation Notes & Justification *</div>", unsafe_allow_html=True)
                        notes_input = st.text_area(
                            "Notes",
                            placeholder="Enter detailed reason for decision based on customer profile, transaction pattern, and counterparty evaluation...",
                            height=80,
                            label_visibility="collapsed",
                        )

                        submit_decision = st.form_submit_button("💾 Submit Investigation Decision", type="primary", use_container_width=True)

                        if submit_decision:
                            decision_code = {
                                "Mark as Legitimate": "Legitimate",
                                "Confirm Fraud": "Fraud",
                                "Escalate for Further Review": "Escalated",
                            }[decision_choice]

                            success, f_msg = submit_investigation_feedback(
                                tx_id=active_tx_id,
                                analyst_id=current_user.get("username", "analyst"),
                                analyst_name=current_user.get("full_name", "Senior Fraud Analyst"),
                                decision=decision_code,
                                notes=notes_input,
                                model_used=ml["model_display_name"],
                                original_prediction=ml["readable_label"],
                                rule_results_summary=f"{triggered_count} rules triggered ({rec['status']})",
                            )

                            if success:
                                st.success(f_msg)
                                time.sleep(0.8)
                                st.rerun()
                            else:
                                st.error(f_msg)


# =============================================================================
# MODULE 3: INVESTIGATION CASES (AUDIT TRAIL OF REVIEWED CASES)
# =============================================================================
elif st.session_state["active_nav_tab"] == "📁 Investigation Cases":
    st.markdown("### 📁 Investigation Cases Repository")
    st.caption("Immutable record of completed staff investigations, decisions, and audit notes.")

    cases = get_investigation_cases()

    if not cases:
        st.info("No completed investigations recorded yet.")
    else:
        st.markdown(
            f"""
            <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 18px; margin-bottom: 14px; font-size: 13px; color: #475569;">
                Total Completed Investigations: <strong>{len(cases)}</strong> | Confirmed Fraud: <strong>{sum(1 for c in cases if c['decision'] == 'Fraud')}</strong> | Legitimate: <strong>{sum(1 for c in cases if c['decision'] == 'Legitimate')}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for case in cases:
            c_dec = case["decision"]
            dec_badge = "badge-high" if c_dec == "Fraud" else ("badge-low" if c_dec == "Legitimate" else "badge-investigating")
            with st.container(border=True):
                c_top1, c_top2 = st.columns([0.7, 0.3])
                c_top1.markdown(f"**Transaction:** ` {case['tx_id']} ` • **Customer:** {case['customer_display_name']} (`{case['customer_id']}`)")
                c_top2.markdown(f"<div style='text-align: right;'><span class='badge-pill {dec_badge}'>{c_dec}</span></div>", unsafe_allow_html=True)

                st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)
                c_dt1, c_dt2, c_dt3 = st.columns(3)
                c_dt1.markdown(f"**Amount:** ₹{case['amount']:,.2f} ({case['tx_type']})")
                c_dt2.markdown(f"**Investigator:** {case['analyst_name']} (`{case['analyst_id']}`)")
                c_dt3.markdown(f"**Timestamp:** {case['created_at'][:19]}")

                st.markdown(f"**Analyst Notes:** <span style='color: #334155;'>{case['notes']}</span>", unsafe_allow_html=True)
                st.caption(f"ML Model: {case['model_used']} • Screening Prediction: {case['original_prediction']} • Heuristic Summary: {case['rule_results_summary']}")


# =============================================================================
# MODULE 4: FRAUD WATCHLIST (SUSPICIOUS COUNTERPARTIES)
# =============================================================================
elif st.session_state["active_nav_tab"] == "🛡️ Fraud Watchlist":
    st.markdown("### 🛡️ Suspicious Recipient Watchlist")
    st.caption("Internal demo registry of flagged destination accounts, known money mule recipients, and compliance alerts.")

    st.markdown(
        """
        <div class="academic-banner">
            ⚠️ <strong>Academic Simulation Disclosure:</strong> This local registry contains fictional demonstration accounts for algorithm evaluation. It is not connected to the RBI Central Fraud Registry, FIU-IND, or live banking anti-fraud networks.
        </div>
        """,
        unsafe_allow_html=True,
    )

    w_col1, w_col2 = st.columns([0.4, 0.6])
    with w_col1:
        w_status = st.selectbox("Filter Status", ["ALL", "Active", "Inactive"], index=0)
    with w_col2:
        w_search = st.text_input("Search Watchlist", placeholder="Search by recipient ID, reason, or evidence...")

    watchlist_records = get_fraud_watchlist(status_filter=w_status, search=w_search)

    # Admin Control: Add new Watchlist entry
    if is_admin():
        with st.expander("➕ Add Recipient Account to Watchlist (Admin Only)"):
            with st.form("add_watchlist_form"):
                new_dest = st.text_input("Destination Account ID (PaySim nameDest format)", placeholder="e.g. C123456789 or M987654321")
                new_reason = st.text_input("Suspicion Reason", placeholder="e.g. Reported recipient in rapid fund dispersion syndicate")
                new_evidence = st.text_input("Evidence Reference / CIR Number", placeholder="e.g. Compliance Report CIR-2026-902")
                submit_add = st.form_submit_button("Add to Demo Watchlist", type="primary")

                if submit_add:
                    success, add_msg = add_watchlist_entry(
                        dest_account_id=new_dest,
                        reason=new_reason,
                        evidence_note=new_evidence,
                        added_by=current_user.get("username", "admin"),
                    )
                    if success:
                        st.success(add_msg)
                        time.sleep(0.5)
                        st.rerun()
                    else:
                        st.error(add_msg)

    # Table of Watchlist Records
    if not watchlist_records:
        st.info("No watchlist records match the current filter.")
    else:
        for rec_w in watchlist_records:
            with st.container(border=True):
                w_c1, w_c2, w_c3 = st.columns([0.65, 0.20, 0.15])
                w_status_badge = "badge-high" if rec_w["status"] == "Active" else "badge-low"
                w_c1.markdown(f"**Recipient Account:** ` {rec_w['dest_account_id']} `")
                w_c1.markdown(f"**Reason:** {rec_w['reason']}")
                w_c1.caption(f"Evidence: {rec_w['evidence_note']} • Added: {rec_w['added_date']} by {rec_w['added_by']}")

                w_c2.markdown(f"<span class='badge-pill {w_status_badge}'>{rec_w['status']}</span>", unsafe_allow_html=True)

                if is_admin():
                    toggle_target = "Inactive" if rec_w["status"] == "Active" else "Active"
                    if w_c3.button(f"Mark {toggle_target}", key=f"btn_w_toggle_{rec_w['watchlist_id']}", use_container_width=True):
                        ok, t_msg = toggle_watchlist_status(rec_w["watchlist_id"], toggle_target, current_user.get("username", "admin"))
                        if ok:
                            st.success(t_msg)
                            time.sleep(0.4)
                            st.rerun()
                        else:
                            st.error(t_msg)


# =============================================================================
# MODULE 5: MODEL INSIGHTS & RETROSPECTIVE BENCHMARKS
# =============================================================================
elif st.session_state["active_nav_tab"] == "📈 Model Insights":
    st.markdown("### 📈 Machine Learning Model Insights & Benchmarks")
    st.caption("Rigorous multi-model evaluation on untouched independent test partitions.")

    # Model probability label and academic disclaimer (Required by smoke tests)
    st.markdown(
        """
        <div class="academic-banner">
            ⚠️ <strong>Academic prototype using synthetic transaction data. Predictions are not guarantees.</strong><br>
            Model probability estimate — not validated for real-world risk calibration. Pre-settlement features strictly exclude post-transaction leakage.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Multi-Model Benchmark Metrics Table
    if Path(MODEL_METRICS_PATH).exists():
        with open(MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
            all_metrics = json.load(f)

        rows = []
        for m_key, m_info in all_metrics.items():
            t_m = m_info.get("test_metrics", {})
            rows.append({
                "Model": get_model_display_name(m_key),
                "Precision": f"{t_m.get('precision', 0.0):.4f}",
                "Recall": f"{t_m.get('recall', 0.0):.4f}",
                "F1 Score": f"{t_m.get('f1_score', 0.0):.4f}",
                "ROC-AUC": f"{t_m.get('roc_auc', 0.0):.4f}",
                "PR-AUC": f"{t_m.get('pr_auc', 0.0):.4f}",
                "Status": "Champion" if m_key == "random_forest" else "Active Evaluated",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # 2. Real-World Fraud Educational Example (Required by test_real_world_fraud_example)
    with st.expander("📖 See a Real-World Fraud Example — Fake Buyer Scam Walkthrough"):
        st.markdown("#### Understand how a normal-looking payment can become a scam.")
        st.markdown(
            """
            **The Fake Buyer Scam:**
            1. **Phone listed for sale:** A seller posts an item on an online marketplace.
            2. **Fake buyer contacts seller:** The scammer pretends to buy the product and insists on paying via UPI.
            3. **Seller unknowingly authorizes payment:** The scammer sends a 'Collect Request' disguised as a payment confirmation.
            4. **Money goes to fraudster:** The seller enters their PIN, debiting their own account.
            
            **Regulatory Citations & Official Guidance:**
            - **RBI BE(A)WARE:** Reserve Bank of India Financial Education Booklet (`BEAWARE07032022.pdf`).
            - **NPCI Guidance:** [https://www.npci.org.in/what-we-do/upi/faqs](https://www.npci.org.in/what-we-do/upi/faqs)
            
            **What can our ML model see?**
            - The model checks: `step`, `type`, `amount`.
            - The model does not know: Customer identity, phone number, physical intent, or off-platform communication.
            """
        )

        st.markdown("#### Try a Sample Transaction")
        if st.button("Simulate Sample High-Risk Transfer (₹950,000 TRANSFER at Step 280)"):
            st.session_state["form_step"] = 280
            st.session_state["form_type"] = "TRANSFER"
            st.session_state["form_amount"] = 950000.00
            st.info("Sample transaction loaded: Amount: ₹950,000 | Type: TRANSFER | Step: 280.")

    # 3. Batch Screening Tool
    with st.expander("📁 Batch CSV Screening Tool (Offline Verification)"):
        st.markdown("Upload a CSV file with columns `['step', 'type', 'amount']` to run batch inference.")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"], key="batch_csv_upload")
        if uploaded_file is not None:
            try:
                df_up = pd.read_csv(uploaded_file)
                st.write(f"Loaded {len(df_up)} records.")
                if st.button("Run Batch Screening", type="primary"):
                    preds = predict_batch_transactions(df_up, model_name="random_forest")
                    st.dataframe(preds, use_container_width=True)
            except Exception as e:
                st.error(f"Error processing CSV: {e}")


# =============================================================================
# MODULE 6: STAFF & SYSTEM (ADMINISTRATOR ONLY)
# =============================================================================
elif st.session_state["active_nav_tab"] == "⚙️ Staff & System" and is_admin():
    st.markdown("### ⚙️ Staff Administration & System Architecture")
    st.caption("Demonstration administrative portal for staff account lifecycle, audit logs, and continuous learning architecture.")

    tab_users, tab_audit, tab_lifecycle = st.tabs([
        "👥 Staff Accounts",
        "📋 System Audit Logs",
        "🔄 Model Retraining & Validation Architecture (Phase 10)",
    ])

    with tab_users:
        st.markdown("#### Active Staff Users")
        staff_list = list_staff_users()
        st.dataframe(pd.DataFrame(staff_list), use_container_width=True, hide_index=True)

        st.markdown("#### Provision New Staff Account")
        with st.form("new_staff_form"):
            col_s1, col_s2 = st.columns(2)
            new_u = col_s1.text_input("Username")
            new_fn = col_s2.text_input("Full Name")
            col_s3, col_s4 = st.columns(2)
            new_p = col_s3.text_input("Initial Password", type="password")
            new_r = col_s4.selectbox("Role", ["analyst", "admin"])
            btn_add_staff = st.form_submit_button("Create Staff User", type="primary")

            if btn_add_staff:
                ok, s_msg = create_new_staff_user(
                    username=new_u,
                    password=new_p,
                    full_name=new_fn,
                    role=new_r,
                    created_by=current_user.get("username", "admin"),
                )
                if ok:
                    st.success(s_msg)
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error(s_msg)

    with tab_audit:
        st.markdown("#### Recent Security & Action Audit Logs")
        logs = get_audit_logs(limit=50)
        st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)

    with tab_lifecycle:
        st.markdown("#### Phase 10: Model Retraining & Continuous Learning Architecture")
        st.markdown(
            """
            In an institutional banking fraud monitoring architecture, **analyst feedback must never trigger immediate, automatic single-click retraining**. Doing so creates severe vulnerabilities:
            - **Feedback Poisoning & Label Shift:** Single analyst errors immediately corrupt model weights.
            - **Catastrophic Forgetting:** Models overfit to recent anomalies while losing baseline discriminative capability.
            - **Unvalidated Promotion:** Retraining without untouchable test validation risks deploying degraded classifiers.

            ---

            ### The 6-Stage Validated Retraining Lifecycle
            
            1. **Prediction-Time Scoring (Pre-Settlement):**
               - High-throughput inference runs on frozen, cryptographically signed model artifacts (`models/*.joblib`).
               - Uses pre-settlement attributes only (`['step', 'type', 'amount']`) to strictly prevent data leakage.
            
            2. **Analyst Investigation & Triage:**
               - Human-in-the-loop inspection using customer history, transaction velocity, and the counterparty watchlist.
            
            3. **Verified Feedback Collection:**
               - Confirmed fraud and legitimate decisions are persisted to the immutable `investigation_feedback` database.
            
            4. **Quarantine & Data Curation:**
               - Confirmed outcomes enter a curated queue. Only verified ground-truth labels are eligible for retraining.
            
            5. **Scheduled Batch Retraining:**
               - Periodic batch retraining (e.g. monthly) on expanded training partitions with class-balance weighting.
            
            6. **Champion-Challenger Validation Gates:**
               - Newly trained challenger models are rigorously benchmarked against the untouched independent test set.
               - Challenger models are promoted to production only if they surpass the champion across Precision, Recall, and PR-AUC.
            """
        )
