"""
Investigation and Transaction Monitoring Service for FraudVision AI.
Connects the SQLite persistence layer with ML inference, the rule-based engine,
analyst feedback capture, watchlist operations, and audit logging.
"""

import json
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

from src.database import get_db_connection
from src.rule_engine import evaluate_fraud_rules, compute_combined_recommendation
from src.prediction import (
    predict_single_transaction,
    get_model_display_name,
)
from src.auth import log_audit_event


def get_monitoring_kpis() -> Dict[str, int]:
    """Calculates high-level metrics for the Transaction Monitoring dashboard."""
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM transactions;")
    total_tx = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM transactions WHERE status = 'Awaiting Review';")
    awaiting_review = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM transactions WHERE risk_priority = 'HIGH' OR status = 'Under Investigation';")
    flagged = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM transactions WHERE status LIKE 'Reviewed%';")
    reviewed_cases = cur.fetchone()[0]

    conn.close()
    return {
        "total_transactions": total_tx,
        "awaiting_review": awaiting_review,
        "flagged_transactions": flagged,
        "reviewed_cases": reviewed_cases,
    }


def get_transactions_list(
    tx_type: Optional[str] = None,
    status: Optional[str] = None,
    risk_priority: Optional[str] = None,
    customer_id: Optional[str] = None,
    search: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieves transactions with customer display information and optional filters."""
    conn = get_db_connection()
    cur = conn.cursor()

    query = """
    SELECT 
        t.tx_id,
        t.customer_id,
        c.display_name AS customer_display_name,
        c.masked_account,
        t.dest_account_id,
        t.dest_display_name,
        t.amount,
        t.tx_type,
        t.step,
        t.simulated_timestamp,
        t.status,
        t.risk_priority,
        t.created_at
    FROM transactions t
    JOIN customers c ON t.customer_id = c.customer_id
    WHERE 1=1
    """
    params: List[Any] = []

    if tx_type and tx_type != "ALL":
        query += " AND t.tx_type = ?"
        params.append(tx_type)

    if status and status != "ALL":
        query += " AND t.status = ?"
        params.append(status)

    if risk_priority and risk_priority != "ALL":
        query += " AND t.risk_priority = ?"
        params.append(risk_priority)

    if customer_id and customer_id.strip():
        query += " AND (t.customer_id LIKE ? OR c.orig_account_id LIKE ?)"
        params.append(f"%{customer_id.strip()}%")
        params.append(f"%{customer_id.strip()}%")

    if search and search.strip():
        term = f"%{search.strip()}%"
        query += """ AND (
            t.tx_id LIKE ? OR 
            c.display_name LIKE ? OR 
            t.customer_id LIKE ? OR 
            t.dest_account_id LIKE ? OR 
            t.dest_display_name LIKE ?
        )"""
        params.extend([term, term, term, term, term])

    query += " ORDER BY CASE t.risk_priority WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 ELSE 3 END, t.step DESC, t.tx_id ASC;"

    cur.execute(query, params)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_transaction_by_id(tx_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a single transaction by ID joined with customer information."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT 
        t.tx_id,
        t.customer_id,
        c.orig_account_id,
        c.display_name AS customer_display_name,
        c.masked_account,
        c.account_type,
        c.account_age_years,
        c.baseline_avg_amount,
        c.total_prior_txs,
        c.status AS customer_status,
        t.dest_account_id,
        t.dest_display_name,
        t.amount,
        t.tx_type,
        t.step,
        t.simulated_timestamp,
        t.status,
        t.risk_priority,
        t.created_at
    FROM transactions t
    JOIN customers c ON t.customer_id = c.customer_id
    WHERE t.tx_id = ?;
    """, (tx_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_customer_history(customer_id: str) -> List[Dict[str, Any]]:
    """Fetches historical prior transactions for a given customer."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT history_id, customer_id, dest_account_id, dest_display_name, amount, tx_type, step, simulated_timestamp, status
    FROM transaction_history
    WHERE customer_id = ?
    ORDER BY step DESC;
    """, (customer_id,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_active_watchlist_map() -> Dict[str, Dict[str, Any]]:
    """Returns a lookup dictionary of active watchlist accounts."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT watchlist_id, dest_account_id, reason, status, added_by, added_date, evidence_note
    FROM fraud_watchlist
    WHERE status = 'Active';
    """)
    rows = cur.fetchall()
    conn.close()
    return {r["dest_account_id"]: dict(r) for r in rows}


def scan_transaction(
    tx_id: str,
    model_name: str = "random_forest",
    staff_username: str = "analyst",
) -> Dict[str, Any]:
    """
    Executes Phase 4 Scan Transaction:
    1. Validates transaction input attributes.
    2. Runs genuine ML model inference on [step, type, amount].
    3. Evaluates local rule engine against customer baseline and history.
    4. Evaluates suspicious recipient watchlist match.
    5. Computes overall review recommendation.
    6. Persists scan outcome into scan_results and logs audit entry.
    """
    tx = get_transaction_by_id(tx_id)
    if not tx:
        raise ValueError(f"Transaction with ID '{tx_id}' not found.")

    # 1. ML Model Inference
    # The saved models strictly expect ['step', 'type', 'amount']
    ml_result = predict_single_transaction(
        step=int(tx["step"]),
        transaction_type=str(tx["tx_type"]),
        amount=float(tx["amount"]),
        model_name=model_name,
    )

    # 2. Customer Context & Watchlist Evaluation
    history = get_customer_history(tx["customer_id"])
    watchlist_map = get_active_watchlist_map()

    rule_summary = evaluate_fraud_rules(
        tx_amount=float(tx["amount"]),
        tx_type=str(tx["tx_type"]),
        step=int(tx["step"]),
        dest_account_id=str(tx["dest_account_id"]),
        customer_baseline_avg=float(tx["baseline_avg_amount"]),
        customer_history=history,
        active_watchlist=watchlist_map,
    )

    # 3. Overall Recommendation
    recommendation = compute_combined_recommendation(
        ml_is_fraud=ml_result["is_fraud"],
        ml_score=ml_result["score"],
        rule_summary=rule_summary,
    )

    # 4. Persist to scan_results table
    now_iso = datetime.now().isoformat()
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO scan_results
    (tx_id, model_name, ml_predicted_class, ml_score, ml_score_label, rules_triggered_json, recommendation, scanned_by, scanned_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        tx_id,
        model_name,
        1 if ml_result["is_fraud"] else 0,
        float(ml_result["score"]),
        ml_result.get("score_label", "Model Score"),
        json.dumps(rule_summary["triggered_rules"]),
        recommendation["status"],
        staff_username,
        now_iso,
    ))
    conn.commit()
    conn.close()

    # Log audit event
    log_audit_event(
        staff_username,
        "SCAN_TRANSACTION",
        "transactions",
        tx_id,
        f"Scanned with {model_name}. ML class: {ml_result['is_fraud']}, rules triggered: {rule_summary['triggered_count']}, rec: {recommendation['status']}.",
    )

    return {
        "transaction": tx,
        "ml_result": ml_result,
        "rule_summary": rule_summary,
        "recommendation": recommendation,
        "scanned_at": now_iso,
        "scanned_by": staff_username,
    }


def submit_investigation_feedback(
    tx_id: str,
    analyst_id: str,
    analyst_name: str,
    decision: str,
    notes: str,
    model_used: str,
    original_prediction: str,
    rule_results_summary: str,
) -> Tuple[bool, str]:
    """
    Persists staff investigation decision into investigation_feedback,
    updates transaction status in transactions table, and logs audit record.
    """
    if decision not in ["Legitimate", "Fraud", "Escalated"]:
        return False, "Invalid decision type. Must be 'Legitimate', 'Fraud', or 'Escalated'."

    if not notes or len(notes.strip()) < 5:
        return False, "Please enter an investigation note explaining the basis for your decision (at least 5 characters)."

    new_status = {
        "Legitimate": "Reviewed - Legitimate",
        "Fraud": "Reviewed - Fraud",
        "Escalated": "Under Investigation",
    }[decision]

    now_iso = datetime.now().isoformat()
    conn = get_db_connection()
    cur = conn.cursor()

    try:
        # Update transaction status
        cur.execute("""
        UPDATE transactions
        SET status = ?
        WHERE tx_id = ?;
        """, (new_status, tx_id))

        # Insert investigation feedback
        cur.execute("""
        INSERT INTO investigation_feedback
        (tx_id, analyst_id, analyst_name, decision, notes, model_used, original_prediction, rule_results_summary, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (
            tx_id,
            analyst_id,
            analyst_name,
            decision,
            notes.strip(),
            model_used,
            original_prediction,
            rule_results_summary,
            now_iso,
        ))
        conn.commit()
    except Exception as e:
        conn.close()
        return False, f"Failed to record investigation feedback: {e}"

    conn.close()

    log_audit_event(
        analyst_id,
        "SUBMIT_FEEDBACK",
        "transactions",
        tx_id,
        f"Decision: {decision}. Status updated to '{new_status}'. Note: {notes[:60]}...",
    )
    return True, f"Investigation feedback recorded. Transaction status updated to '{new_status}'."


def get_investigation_cases() -> List[Dict[str, Any]]:
    """Retrieves all feedback records with transaction and customer details."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT 
        f.feedback_id,
        f.tx_id,
        f.analyst_id,
        f.analyst_name,
        f.decision,
        f.notes,
        f.model_used,
        f.original_prediction,
        f.rule_results_summary,
        f.created_at,
        t.customer_id,
        c.display_name AS customer_display_name,
        t.amount,
        t.tx_type,
        t.dest_account_id,
        t.status AS current_status
    FROM investigation_feedback f
    JOIN transactions t ON f.tx_id = t.tx_id
    JOIN customers c ON t.customer_id = c.customer_id
    ORDER BY f.feedback_id DESC;
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_fraud_watchlist(status_filter: Optional[str] = None, search: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves suspicious recipient accounts from the demo watchlist table."""
    conn = get_db_connection()
    cur = conn.cursor()

    query = "SELECT watchlist_id, dest_account_id, reason, status, added_by, added_date, evidence_note FROM fraud_watchlist WHERE 1=1"
    params: List[Any] = []

    if status_filter and status_filter != "ALL":
        query += " AND status = ?"
        params.append(status_filter)

    if search and search.strip():
        term = f"%{search.strip()}%"
        query += " AND (dest_account_id LIKE ? OR reason LIKE ? OR evidence_note LIKE ?)"
        params.extend([term, term, term])

    query += " ORDER BY watchlist_id DESC;"
    cur.execute(query, params)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_watchlist_entry(
    dest_account_id: str,
    reason: str,
    evidence_note: str,
    added_by: str,
) -> Tuple[bool, str]:
    """Adds a recipient account to the demo watchlist (Admin only)."""
    dest_account_id = dest_account_id.strip()
    reason = reason.strip()
    evidence_note = evidence_note.strip()

    if not dest_account_id:
        return False, "Recipient Account ID is required."
    if not reason:
        return False, "Reason for listing is required."

    now_date = datetime.now().strftime("%Y-%m-%d")
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
        INSERT INTO fraud_watchlist (dest_account_id, reason, status, added_by, added_date, evidence_note)
        VALUES (?, ?, 'Active', ?, ?, ?);
        """, (dest_account_id, reason, added_by, now_date, evidence_note))
        conn.commit()
    except Exception as e:
        conn.close()
        return False, f"Failed to add recipient to watchlist: {e}"

    conn.close()
    log_audit_event(
        added_by,
        "ADD_WATCHLIST",
        "fraud_watchlist",
        dest_account_id,
        f"Added recipient {dest_account_id} to watchlist. Reason: {reason}",
    )
    return True, f"Recipient account '{dest_account_id}' added to demo watchlist."


def toggle_watchlist_status(watchlist_id: int, new_status: str, staff_username: str) -> Tuple[bool, str]:
    """Toggles status between 'Active' and 'Inactive' (Admin only)."""
    if new_status not in ["Active", "Inactive"]:
        return False, "Status must be 'Active' or 'Inactive'."

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT dest_account_id FROM fraud_watchlist WHERE watchlist_id = ?;", (watchlist_id,))
    row = cur.fetchone()
    if not row:
        conn.close()
        return False, f"Watchlist record #{watchlist_id} not found."

    dest_id = row["dest_account_id"]
    cur.execute("UPDATE fraud_watchlist SET status = ? WHERE watchlist_id = ?;", (new_status, watchlist_id))
    conn.commit()
    conn.close()

    log_audit_event(
        staff_username,
        "UPDATE_WATCHLIST_STATUS",
        "fraud_watchlist",
        dest_id,
        f"Changed status of {dest_id} to {new_status}.",
    )
    return True, f"Watchlist status for '{dest_id}' updated to {new_status}."


def get_audit_logs(limit: int = 100) -> List[Dict[str, Any]]:
    """Retrieves system audit events in reverse chronological order."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT log_id, staff_username, action, target_type, target_id, details, timestamp
    FROM audit_logs
    ORDER BY log_id DESC
    LIMIT ?;
    """, (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows

