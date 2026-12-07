"""
Local Rule-Based Fraud Detection Engine for FraudVision AI.
Provides deterministic, explainable financial fraud heuristics evaluated against
customer baseline, transaction history, and the internal demo watchlist.
"""

from typing import Dict, Any, List, Tuple, Optional


def evaluate_fraud_rules(
    tx_amount: float,
    tx_type: str,
    step: int,
    dest_account_id: str,
    customer_baseline_avg: float,
    customer_history: List[Dict[str, Any]],
    active_watchlist: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Evaluates 5 distinct, transparent fraud monitoring rules against transaction and customer context.
    Returns:
    {
        "rules_evaluated": List[Dict],
        "triggered_count": int,
        "triggered_rules": List[Dict],
        "passed_rules": List[Dict],
        "watchlist_match": Optional[Dict],
        "has_high_severity": bool,
    }
    """
    rules_results = []

    # Rule 1: Unusually High Amount vs. Customer Baseline
    ratio = round(tx_amount / max(1.0, customer_baseline_avg), 1)
    rule_1_triggered = ratio >= 3.0
    rules_results.append({
        "rule_id": "RULE_HIGH_AMOUNT",
        "name": "Unusually High Amount",
        "triggered": rule_1_triggered,
        "severity": "HIGH" if ratio >= 5.0 else ("MEDIUM" if rule_1_triggered else "LOW"),
        "observed_value": f"₹{tx_amount:,.2f} ({ratio:.1f}x baseline)",
        "threshold": f"> 3.0x customer baseline (₹{customer_baseline_avg * 3:,.2f})",
        "explanation": (
            f"Transaction amount is {ratio:.1f}x greater than customer's historical baseline average of ₹{customer_baseline_avg:,.2f}."
            if rule_1_triggered else
            f"Transaction amount conforms to expected variance from baseline (₹{customer_baseline_avg:,.2f})."
        ),
    })

    # Rule 2: Transaction Velocity (Short simulation window)
    # Check history within 12 simulation steps (~half day)
    recent_count = sum(1 for h in customer_history if abs(step - int(h.get("step", 0))) <= 12)
    rule_2_triggered = recent_count >= 2
    rules_results.append({
        "rule_id": "RULE_VELOCITY",
        "name": "Transaction Velocity",
        "triggered": rule_2_triggered,
        "severity": "HIGH" if recent_count >= 3 else ("MEDIUM" if rule_2_triggered else "LOW"),
        "observed_value": f"{recent_count} transactions within 12 simulation steps",
        "threshold": ">= 2 transactions in 12-step window",
        "explanation": (
            f"Customer executed {recent_count} transactions in rapid succession within 12 simulation steps, indicating elevated velocity."
            if rule_2_triggered else
            "Transaction spacing is within normal operational pacing limits."
        ),
    })

    # Rule 3: New Beneficiary
    prior_dests = [h.get("dest_account_id") for h in customer_history if h.get("dest_account_id")]
    rule_3_triggered = (dest_account_id not in prior_dests) and (tx_type in ["TRANSFER", "CASH_OUT", "PAYMENT"])
    rules_results.append({
        "rule_id": "RULE_NEW_BENEFICIARY",
        "name": "New Beneficiary Counterparty",
        "triggered": rule_3_triggered,
        "severity": "MEDIUM" if rule_3_triggered else "LOW",
        "observed_value": f"Recipient '{dest_account_id}' has 0 historical transfers from this customer",
        "threshold": "Beneficiary never previously encountered in recorded history",
        "explanation": (
            f"First interaction with counterparty '{dest_account_id}'. No historical settlement relationship established."
            if rule_3_triggered else
            f"Known counterparty with {prior_dests.count(dest_account_id)} prior transactions."
        ),
    })

    # Rule 4: Suspicious Recipient Watchlist Match
    watchlist_entry = active_watchlist.get(dest_account_id)
    rule_4_triggered = watchlist_entry is not None
    rules_results.append({
        "rule_id": "RULE_WATCHLIST_MATCH",
        "name": "Suspicious Recipient Watchlist",
        "triggered": rule_4_triggered,
        "severity": "HIGH" if rule_4_triggered else "LOW",
        "observed_value": (
            f"MATCH FOUND: '{dest_account_id}' in Demo Watchlist ({watchlist_entry.get('evidence_note', '')})"
            if rule_4_triggered else
            f"Recipient '{dest_account_id}' is clean"
        ),
        "threshold": "Active entry in internal demo suspicious-counterparty registry",
        "explanation": (
            f"Destination account matches an active watchlist record: {watchlist_entry.get('reason')}."
            if rule_4_triggered else
            "Recipient is not listed on any local suspicious watchlist."
        ),
    })

    # Rule 5: High-Risk Transaction Pattern
    is_pattern_risky = (tx_type in ["TRANSFER", "CASH_OUT"]) and (tx_amount >= 200000)
    rules_results.append({
        "rule_id": "RULE_PATTERN",
        "name": "High-Risk Transaction Pattern",
        "triggered": is_pattern_risky,
        "severity": "HIGH" if tx_amount >= 500000 else ("MEDIUM" if is_pattern_risky else "LOW"),
        "observed_value": f"{tx_type} of ₹{tx_amount:,.2f}",
        "threshold": "TRANSFER or CASH_OUT >= ₹200,000",
        "explanation": (
            f"High-value {tx_type} (₹{tx_amount:,.2f}) matches known banking fraud offloading typologies."
            if is_pattern_risky else
            f"Transaction type ({tx_type}) and amount are consistent with standard payment channels."
        ),
    })

    triggered = [r for r in rules_results if r["triggered"]]
    passed = [r for r in rules_results if not r["triggered"]]
    has_high = any(r["severity"] == "HIGH" for r in triggered)

    return {
        "rules_evaluated": rules_results,
        "triggered_count": len(triggered),
        "triggered_rules": triggered,
        "passed_rules": passed,
        "watchlist_match": watchlist_entry,
        "has_high_severity": has_high,
    }


def compute_combined_recommendation(
    ml_is_fraud: bool,
    ml_score: float,
    rule_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Computes an honest, explainable overall review recommendation without artificial
    probability arithmetic or automated fund freezes.
    Outputs:
    - status: 'HIGH PRIORITY' | 'REVIEW REQUIRED' | 'LOW RISK'
    - title: Human-readable badge text
    - color: '#EF4444' | '#F59E0B' | '#10B981'
    - background: RGBA/Hex container styling
    - justification: Clear bulleted explanation of why this status was chosen
    - suggested_action: Guidance for the human analyst
    """
    triggered_rules = rule_summary["triggered_rules"]
    watchlist_matched = rule_summary.get("watchlist_match") is not None
    triggered_count = len(triggered_rules)

    reasons = []

    if watchlist_matched:
        reasons.append("Recipient account matched an active suspicious counterparty watchlist record.")
    if ml_is_fraud:
        reasons.append(f"Trained machine learning model classified transaction as suspicious (score: {ml_score:.2%}).")
    if triggered_count >= 3:
        reasons.append(f"Multiple ({triggered_count}) distinct business fraud rules were breached.")
    elif triggered_count > 0:
        names = ", ".join(f"'{r['name']}'" for r in triggered_rules)
        reasons.append(f"Triggered rule(s): {names}.")

    # Decision Matrix
    if watchlist_matched or (ml_is_fraud and triggered_count >= 1) or triggered_count >= 3:
        status = "HIGH PRIORITY"
        title = "HIGH PRIORITY — Multiple Strong Risk Indicators"
        color = "#DC2626"
        badge_bg = "#FEF2F2"
        border_color = "#F87171"
        suggested_action = (
            "Immediate human analyst investigation required. Verify beneficiary identity and request customer confirmation."
        )
    elif triggered_count >= 1 or ml_is_fraud or ml_score >= 0.30:
        status = "REVIEW REQUIRED"
        title = "REVIEW REQUIRED — Elevated Indicators Detected"
        color = "#D97706"
        badge_bg = "#FFFBEB"
        border_color = "#FCD34D"
        suggested_action = (
            "Review transaction details and customer history. Contact customer if unexpected."
        )
    else:
        status = "LOW RISK"
        title = "LOW RISK — Standard Pacing & Profile Concordance"
        color = "#059669"
        badge_bg = "#F0FDF4"
        border_color = "#86EFAC"
        suggested_action = (
            "No anomalous behavior detected. Transaction is suitable for standard straight-through processing."
        )
        reasons.append("Machine learning model predicted likely legitimate settlement.")
        reasons.append("Zero business rules or watchlist matches were triggered.")

    return {
        "status": status,
        "title": title,
        "color": color,
        "badge_bg": badge_bg,
        "border_color": border_color,
        "justification": reasons,
        "suggested_action": suggested_action,
    }

