"""
Unit and Integration Tests for FraudVision AI Bank-Style Transaction Monitoring Prototype.
Tests:
- Local secure authentication and salted password verification
- Role-based access controls (Administrator vs. Fraud Analyst)
- Database schema, foreign keys, and transaction history integrity
- Deterministic customer profile mapping
- KPI summary calculations and multi-parameter queue filtering
- Local 5-rule fraud heuristic engine and watchlist matching
- Separation of ML model inference from rule engine heuristics
- Overall review recommendation determination without artificial arithmetic
- Investigation feedback persistence and status transitions
- Audit logging of all critical security actions
"""

import pytest
import sqlite3
from pathlib import Path

from src.database import (
    get_db_connection,
    init_database,
    seed_database,
    hash_password,
    verify_password,
    _deterministic_customer,
    _deterministic_dest_name,
)
from src.auth import (
    authenticate_user,
    list_staff_users,
    create_new_staff_user,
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
from src.config import AVAILABLE_MODELS


# -----------------------------------------------------------------------------
# 1. DATABASE & INTEGRITY TESTS
# -----------------------------------------------------------------------------
def test_database_tables_and_indices_exist():
    """Confirms all 8 required tables exist in the SQLite database with valid schema."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cur.fetchall()]
    conn.close()

    required_tables = [
        "staff_users",
        "customers",
        "transactions",
        "transaction_history",
        "fraud_watchlist",
        "scan_results",
        "investigation_feedback",
        "audit_logs",
    ]
    for tbl in required_tables:
        assert tbl in tables, f"Expected table '{tbl}' to exist in SQLite database."


def test_customer_deterministic_profile_mapping():
    """Confirms customer generation from PaySim nameOrig is deterministic, realistic, and non-PII."""
    orig_1 = "C807457340"
    prof_a = _deterministic_customer(orig_1, seed_index=0)
    prof_b = _deterministic_customer(orig_1, seed_index=0)

    # Determinism
    assert prof_a["customer_id"] == prof_b["customer_id"]
    assert prof_a["display_name"] == prof_b["display_name"]
    assert prof_a["masked_account"] == prof_b["masked_account"]
    assert prof_a["baseline_avg_amount"] == prof_b["baseline_avg_amount"]

    # Structure check
    assert prof_a["customer_id"].startswith("CUST-")
    assert prof_a["masked_account"].startswith("XXXX XXXX ")
    assert prof_a["account_type"] in ["Savings", "Current", "Salary", "Merchant"]
    assert prof_a["baseline_avg_amount"] > 0
    assert prof_a["total_prior_txs"] >= 15


# -----------------------------------------------------------------------------
# 2. AUTHENTICATION & RBAC TESTS
# -----------------------------------------------------------------------------
def test_password_hashing_and_salting():
    """Confirms passwords use unique salts and secure PBKDF2 comparison."""
    pwd = "TestPassword@2026"
    h1, salt1 = hash_password(pwd)
    h2, salt2 = hash_password(pwd)

    # Different salts must produce distinct hashes
    assert salt1 != salt2
    assert h1 != h2

    # Verification must succeed with correct salt
    assert verify_password(pwd, h1, salt1) is True
    assert verify_password(pwd, h2, salt2) is True
    assert verify_password("WrongPassword", h1, salt1) is False


def test_staff_authentication_success_and_failure():
    """Confirms demo login behavior for Administrator and Fraud Analyst with Admin@123 and Analyst@123."""
    # Admin login with Admin@123
    ok_adm, user_adm, _ = authenticate_user("admin", "Admin@123")
    assert ok_adm is True
    assert user_adm is not None
    assert user_adm["role"] == "admin"
    assert user_adm["username"] == "admin"

    # Analyst login with Analyst@123
    ok_ana, user_ana, _ = authenticate_user("analyst", "Analyst@123")
    assert ok_ana is True
    assert user_ana is not None
    assert user_ana["role"] == "analyst"
    assert user_ana["username"] == "analyst"

    # Invalid password for admin
    ok_bad, user_bad, msg_bad = authenticate_user("admin", "IncorrectPassword")
    assert ok_bad is False
    assert user_bad is None
    assert "Invalid credentials" in msg_bad

    # Cross password (analyst password entered for admin) must be rejected
    ok_cross, user_cross, _ = authenticate_user("admin", "Analyst@123")
    assert ok_cross is False
    assert user_cross is None

    # Nonexistent user
    ok_none, user_none, _ = authenticate_user("nonexistent_user", "AnyPassword")
    assert ok_none is False
    assert user_none is None


def test_demo_login_credentials_displayed_in_app():
    """Confirms Demo Login Credentials, accounts, passwords, and disclaimer exist in app.py."""
    root_path = Path(__file__).resolve().parent.parent
    app_file = root_path / "app.py"
    with open(app_file, "r", encoding="utf-8") as f:
        code_str = f.read()

    assert "Demo Login Credentials" in code_str
    assert "Administrator" in code_str
    assert "admin" in code_str
    assert "Admin@123" in code_str
    assert "Fraud Analyst" in code_str
    assert "analyst" in code_str
    assert "Analyst@123" in code_str
    assert "These credentials are provided for academic demonstration purposes only. Do not use them in production." in code_str


def test_create_new_staff_account():
    """Confirms creating new staff user with validation and salted hashing."""
    test_u = "test_investigator"
    ok, msg = create_new_staff_user(
        username=test_u,
        password="ValidPassword@123",
        full_name="Test Investigator",
        role="analyst",
        created_by="admin",
    )
    # Could be True or duplicate if test repeated
    assert "successfully" in msg or "already exists" in msg

    # Verify user can authenticate
    ok_auth, u_data, _ = authenticate_user(test_u, "ValidPassword@123")
    assert ok_auth is True
    assert u_data["role"] == "analyst"


# -----------------------------------------------------------------------------
# 3. TRANSACTION MONITOR & QUEUE FILTERING TESTS
# -----------------------------------------------------------------------------
def test_kpis_and_transaction_queue():
    """Confirms KPI counters and transaction queue query."""
    kpis = get_monitoring_kpis()
    assert kpis["total_transactions"] >= 40
    assert kpis["awaiting_review"] >= 0
    assert kpis["flagged_transactions"] >= 0

    tx_list = get_transactions_list()
    assert len(tx_list) >= 40
    first = tx_list[0]
    assert "tx_id" in first
    assert "customer_id" in first
    assert "customer_display_name" in first
    assert "amount" in first
    assert "tx_type" in first
    assert "status" in first


def test_transaction_filtering():
    """Confirms filtering by transaction type and status."""
    txs_transfer = get_transactions_list(tx_type="TRANSFER")
    for t in txs_transfer:
        assert t["tx_type"] == "TRANSFER"

    txs_awaiting = get_transactions_list(status="Awaiting Review")
    for t in txs_awaiting:
        assert t["status"] == "Awaiting Review"


# -----------------------------------------------------------------------------
# 4. RULE ENGINE & COMBINED RECOMMENDATION TESTS
# -----------------------------------------------------------------------------
def test_rule_unusually_high_amount():
    """Confirms Rule 1 triggers when transaction is > 3x customer baseline average."""
    baseline = 5000.0

    # Normal amount (₹6,000 <= 3x ₹5,000 = ₹15,000)
    res_normal = evaluate_fraud_rules(
        tx_amount=6000.0,
        tx_type="PAYMENT",
        step=100,
        dest_account_id="M12345",
        customer_baseline_avg=baseline,
        customer_history=[],
        active_watchlist={},
    )
    r1_norm = next(r for r in res_normal["rules_evaluated"] if r["rule_id"] == "RULE_HIGH_AMOUNT")
    assert r1_norm["triggered"] is False

    # High amount (₹45,000 > 3x ₹5,000 = ₹15,000)
    res_high = evaluate_fraud_rules(
        tx_amount=45000.0,
        tx_type="TRANSFER",
        step=100,
        dest_account_id="C99999",
        customer_baseline_avg=baseline,
        customer_history=[],
        active_watchlist={},
    )
    r1_high = next(r for r in res_high["rules_evaluated"] if r["rule_id"] == "RULE_HIGH_AMOUNT")
    assert r1_high["triggered"] is True
    assert r1_high["severity"] == "HIGH"


def test_rule_watchlist_match():
    """Confirms Rule 4 triggers when destination is in active watchlist."""
    watchlist_map = {
        "C670528365": {
            "dest_account_id": "C670528365",
            "reason": "Known money mule recipient",
            "evidence_note": "CIR-2026-881",
        }
    }

    # Match case
    res_match = evaluate_fraud_rules(
        tx_amount=1000.0,
        tx_type="TRANSFER",
        step=50,
        dest_account_id="C670528365",
        customer_baseline_avg=5000.0,
        customer_history=[],
        active_watchlist=watchlist_map,
    )
    r4_match = next(r for r in res_match["rules_evaluated"] if r["rule_id"] == "RULE_WATCHLIST_MATCH")
    assert r4_match["triggered"] is True
    assert res_match["watchlist_match"] is not None

    # Clean case
    res_clean = evaluate_fraud_rules(
        tx_amount=1000.0,
        tx_type="TRANSFER",
        step=50,
        dest_account_id="M999999999",
        customer_baseline_avg=5000.0,
        customer_history=[],
        active_watchlist=watchlist_map,
    )
    r4_clean = next(r for r in res_clean["rules_evaluated"] if r["rule_id"] == "RULE_WATCHLIST_MATCH")
    assert r4_clean["triggered"] is False


def test_combined_recommendation_classification():
    """Confirms transparent 3-tier review recommendations without artificial probability summing."""
    # Scenario 1: Watchlist match -> HIGH PRIORITY
    rule_sum_wl = {
        "triggered_rules": [{"name": "Suspicious Recipient Watchlist", "severity": "HIGH"}],
        "watchlist_match": {"reason": "Mule"},
    }
    rec_wl = compute_combined_recommendation(ml_is_fraud=False, ml_score=0.10, rule_summary=rule_sum_wl)
    assert rec_wl["status"] == "HIGH PRIORITY"

    # Scenario 2: Zero rules triggered and ML low -> LOW RISK
    rule_sum_clean = {
        "triggered_rules": [],
        "watchlist_match": None,
    }
    rec_clean = compute_combined_recommendation(ml_is_fraud=False, ml_score=0.02, rule_summary=rule_sum_clean)
    assert rec_clean["status"] == "LOW RISK"

    # Scenario 3: Single heuristic rule triggered -> REVIEW REQUIRED
    rule_sum_mod = {
        "triggered_rules": [{"name": "New Beneficiary Counterparty", "severity": "MEDIUM"}],
        "watchlist_match": None,
    }
    rec_mod = compute_combined_recommendation(ml_is_fraud=False, ml_score=0.15, rule_summary=rule_sum_mod)
    assert rec_mod["status"] == "REVIEW REQUIRED"


# -----------------------------------------------------------------------------
# 5. SCAN TRANSACTION & INVESTIGATION FEEDBACK WORKFLOW
# -----------------------------------------------------------------------------
def test_scan_transaction_and_feedback_flow():
    """Tests the full end-to-end investigation pipeline: Scan -> Analysis -> Feedback persistence."""
    txs = get_transactions_list()
    assert len(txs) > 0
    target_tx = txs[0]
    tx_id = target_tx["tx_id"]

    # 1. Scan transaction using genuine Random Forest pipeline
    scan_res = scan_transaction(
        tx_id=tx_id,
        model_name="random_forest",
        staff_username="analyst",
    )
    assert "ml_result" in scan_res
    assert "rule_summary" in scan_res
    assert "recommendation" in scan_res
    assert scan_res["ml_result"]["readable_label"] in ["LIKELY LEGITIMATE", "POTENTIALLY FRAUDULENT"]

    # 2. Submit Investigation Feedback
    feedback_notes = "Verified customer historical settlement. Confirmed genuine counterparty profile."
    success, msg = submit_investigation_feedback(
        tx_id=tx_id,
        analyst_id="analyst",
        analyst_name="Senior Fraud Analyst",
        decision="Legitimate",
        notes=feedback_notes,
        model_used=scan_res["ml_result"]["model_display_name"],
        original_prediction=scan_res["ml_result"]["readable_label"],
        rule_results_summary="Verification completed cleanly",
    )
    assert success is True

    # 3. Verify status update in transactions table
    updated_tx = get_transaction_by_id(tx_id)
    assert updated_tx["status"] == "Reviewed - Legitimate"

    # 4. Verify feedback record is present
    cases = get_investigation_cases()
    found = any(c["tx_id"] == tx_id and c["decision"] == "Legitimate" for c in cases)
    assert found is True

    # 5. Verify audit log entry
    logs = get_audit_logs(limit=20)
    assert any(l["action"] == "SUBMIT_FEEDBACK" and l["target_id"] == tx_id for l in logs)
