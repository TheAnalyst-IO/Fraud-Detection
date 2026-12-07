"""
SQLite Database Layer for FraudVision AI Bank-Style Transaction Monitoring Prototype.
Provides schema definition, connection management, deterministic demo seeding,
and transactional operations for customers, transactions, rules, watchlists, and audit logs.
"""

import os
import sqlite3
import hashlib
import secrets
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd

from src.config import DATA_DIR, SAMPLE_DATASET_PATH

DB_PATH = Path(DATA_DIR) / "fraudvision_bank.db"

# Demo Account Default Passwords (read from env or use defaults)
DEFAULT_ADMIN_PASSWORD = os.environ.get("FRAUDVISION_ADMIN_PASSWORD", "Admin@123")
DEFAULT_ANALYST_PASSWORD = os.environ.get("FRAUDVISION_ANALYST_PASSWORD", "Analyst@123")

# Deterministic list of synthetic names for customer profile generation
SYNTHETIC_FIRST_NAMES = [
    "Arun", "Priya", "Rajesh", "Ananya", "Vikram", "Meera", "Suresh", "Kavita",
    "Deepak", "Sunita", "Rohan", "Pooja", "Siddharth", "Neha", "Amitav", "Sangeeta",
    "Rahul", "Divya", "Karthik", "Swati", "Aditya", "Sneha", "Manoj", "Alok"
]
SYNTHETIC_LAST_NAMES = [
    "Kumar", "Sharma", "Patel", "Iyer", "Malhotra", "Nair", "Reddy", "Rao",
    "Gupta", "Sen", "Mehta", "Verma", "Das", "Joshi", "Banerjee", "Choudhury",
    "Saxena", "Menon", "Swaminathan", "Kulkarni", "Tiwari", "Shah", "Pandey", "Singhania"
]
SYNTHETIC_MERCHANT_NAMES = [
    "CloudPay Digital Solutions", "Metro Utilities & Power", "Apex Superstore Retail",
    "FinTech Gateway India", "QuickShop Online Mart", "Prime Electronics Direct",
    "Global Fuel & Energy", "Swift Logistics Hub", "Zenith Telecom Services",
    "Nexus Travel & Booking"
]


def get_db_connection() -> sqlite3.Connection:
    """Creates a thread-safe connection to the SQLite database with row factory enabled."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def hash_password(password: str, salt: Optional[str] = None) -> Tuple[str, str]:
    """Hashes a password using PBKDF2-HMAC-SHA256 with 100,000 iterations."""
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000)
    return dk.hex(), salt


def verify_password(password: str, password_hash: str, salt: str) -> bool:
    """Verifies a plain password against the stored hash and salt."""
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000)
    return secrets.compare_digest(dk.hex(), password_hash)


def init_database() -> None:
    """Initializes the database schema if tables do not exist."""
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS staff_users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        full_name TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('admin', 'analyst')),
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY,
        orig_account_id TEXT UNIQUE NOT NULL,
        display_name TEXT NOT NULL,
        masked_account TEXT NOT NULL,
        account_type TEXT NOT NULL,
        account_age_years INTEGER NOT NULL,
        baseline_avg_amount REAL NOT NULL,
        total_prior_txs INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'Active',
        created_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS transactions (
        tx_id TEXT PRIMARY KEY,
        customer_id TEXT NOT NULL REFERENCES customers(customer_id),
        dest_account_id TEXT NOT NULL,
        dest_display_name TEXT NOT NULL,
        amount REAL NOT NULL,
        tx_type TEXT NOT NULL,
        step INTEGER NOT NULL,
        simulated_timestamp TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'Awaiting Review',
        risk_priority TEXT NOT NULL DEFAULT 'LOW',
        created_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS transaction_history (
        history_id INTEGER PRIMARY KEY AUTOINCREMENT,
        customer_id TEXT NOT NULL REFERENCES customers(customer_id),
        dest_account_id TEXT NOT NULL,
        dest_display_name TEXT NOT NULL,
        amount REAL NOT NULL,
        tx_type TEXT NOT NULL,
        step INTEGER NOT NULL,
        simulated_timestamp TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'Completed'
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS fraud_watchlist (
        watchlist_id INTEGER PRIMARY KEY AUTOINCREMENT,
        dest_account_id TEXT UNIQUE NOT NULL,
        reason TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'Active' CHECK(status IN ('Active', 'Inactive')),
        added_by TEXT NOT NULL,
        added_date TEXT NOT NULL,
        evidence_note TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS scan_results (
        scan_id INTEGER PRIMARY KEY AUTOINCREMENT,
        tx_id TEXT NOT NULL REFERENCES transactions(tx_id),
        model_name TEXT NOT NULL,
        ml_predicted_class INTEGER NOT NULL,
        ml_score REAL NOT NULL,
        ml_score_label TEXT NOT NULL,
        rules_triggered_json TEXT NOT NULL,
        recommendation TEXT NOT NULL,
        scanned_by TEXT NOT NULL,
        scanned_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS investigation_feedback (
        feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
        tx_id TEXT NOT NULL REFERENCES transactions(tx_id),
        analyst_id TEXT NOT NULL,
        analyst_name TEXT NOT NULL,
        decision TEXT NOT NULL CHECK(decision IN ('Legitimate', 'Fraud', 'Escalated')),
        notes TEXT NOT NULL,
        model_used TEXT NOT NULL,
        original_prediction TEXT NOT NULL,
        rule_results_summary TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS audit_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        staff_username TEXT NOT NULL,
        action TEXT NOT NULL,
        target_type TEXT NOT NULL,
        target_id TEXT NOT NULL,
        details TEXT NOT NULL,
        timestamp TEXT NOT NULL
    );
    """)

    # Performance indices
    cur.execute("CREATE INDEX IF NOT EXISTS idx_tx_status ON transactions(status);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_tx_cust ON transactions(customer_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_tx_dest ON transactions(dest_account_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_hist_cust ON transaction_history(customer_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_watchlist_dest ON fraud_watchlist(dest_account_id);")

    conn.commit()
    conn.close()


def _deterministic_customer(orig_account_id: str, seed_index: int) -> Dict[str, Any]:
    """Generates a synthetic demo customer profile deterministically from PaySim nameOrig."""
    h = int(hashlib.md5(orig_account_id.encode("utf-8")).hexdigest()[:8], 16)
    first_name = SYNTHETIC_FIRST_NAMES[h % len(SYNTHETIC_FIRST_NAMES)]
    last_name = SYNTHETIC_LAST_NAMES[(h // 7) % len(SYNTHETIC_LAST_NAMES)]
    display_name = f"{first_name} {last_name}"
    
    # Customer ID: CUST-10xxx
    cust_num = 10000 + (h % 90000)
    customer_id = f"CUST-{cust_num}"
    
    # Masked account: XXXX XXXX [last 4 digits of account hash]
    last_four = f"{h % 10000:04d}"
    masked_account = f"XXXX XXXX {last_four}"
    
    account_types = ["Savings", "Current", "Salary", "Merchant"]
    account_type = account_types[(h // 13) % len(account_types)]
    
    account_age_years = 1 + (h % 8)
    total_prior_txs = 15 + (h % 85)
    
    # Baseline average transaction based on account type
    base_ranges = {
        "Savings": (2500, 8000),
        "Salary": (4000, 15000),
        "Current": (12000, 45000),
        "Merchant": (20000, 60000),
    }
    low, high = base_ranges.get(account_type, (3000, 12000))
    baseline_avg_amount = round(low + (h % (high - low)), 2)
    
    return {
        "customer_id": customer_id,
        "orig_account_id": orig_account_id,
        "display_name": display_name,
        "masked_account": masked_account,
        "account_type": account_type,
        "account_age_years": account_age_years,
        "baseline_avg_amount": baseline_avg_amount,
        "total_prior_txs": total_prior_txs,
        "status": "Active",
    }


def _deterministic_dest_name(dest_account_id: str) -> str:
    """Generates synthetic recipient display name."""
    h = int(hashlib.md5(dest_account_id.encode("utf-8")).hexdigest()[:8], 16)
    if dest_account_id.startswith("M"):
        return SYNTHETIC_MERCHANT_NAMES[h % len(SYNTHETIC_MERCHANT_NAMES)]
    else:
        fn = SYNTHETIC_FIRST_NAMES[(h // 3) % len(SYNTHETIC_FIRST_NAMES)]
        ln = SYNTHETIC_LAST_NAMES[(h // 11) % len(SYNTHETIC_LAST_NAMES)]
        return f"{fn} {ln}"


def _step_to_simulated_time(step: int) -> str:
    """Converts PaySim hourly simulation step into an honest simulated bank time label."""
    day = (step // 24) + 1
    hour = step % 24
    return f"Step {step} (Simulated Day {day:02d}, {hour:02d}:00)"


def seed_database(force_reseed: bool = False) -> None:
    """Populates database with demo staff users, watchlist records, and sample transactions."""
    init_database()
    conn = get_db_connection()
    cur = conn.cursor()

    # Check if already seeded
    cur.execute("SELECT COUNT(*) FROM staff_users;")
    staff_count = cur.fetchone()[0]

    if staff_count > 0 and not force_reseed:
        conn.close()
        ensure_demo_accounts_synced()
        return

    if force_reseed:
        for tbl in ["audit_logs", "investigation_feedback", "scan_results",
                    "transaction_history", "transactions", "fraud_watchlist",
                    "customers", "staff_users"]:
            cur.execute(f"DELETE FROM {tbl};")

    now_iso = datetime.now().isoformat()

    # 1. Seed Staff Users (Passwords hashed with PBKDF2-HMAC-SHA256)
    admin_hash, admin_salt = hash_password(DEFAULT_ADMIN_PASSWORD)
    analyst_hash, analyst_salt = hash_password(DEFAULT_ANALYST_PASSWORD)

    cur.execute("""
    INSERT INTO staff_users (username, password_hash, salt, full_name, role, is_active, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?);
    """, ("admin", admin_hash, admin_salt, "System Administrator", "admin", 1, now_iso))

    cur.execute("""
    INSERT INTO staff_users (username, password_hash, salt, full_name, role, is_active, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?);
    """, ("analyst", analyst_hash, analyst_salt, "Senior Fraud Analyst", "analyst", 1, now_iso))

    # Log user creation
    cur.execute("""
    INSERT INTO audit_logs (staff_username, action, target_type, target_id, details, timestamp)
    VALUES ('SYSTEM', 'SEED_USERS', 'staff_users', 'admin, analyst', 'Initialized demo staff accounts with salted PBKDF2 hashes.', ?);
    """, (now_iso,))

    # 2. Seed Suspicious Recipient Watchlist (Demo fictional records)
    demo_watchlist = [
        ("C670528365", "Reported mule account linked to rapid cross-border off-ramping.", "Active", "admin", "Cyber Incident CIR-2026-881"),
        ("M430580116", "High velocity terminal reported in merchant payment deflection scheme.", "Active", "admin", "Merchant Audit MA-2026-042"),
        ("C998460910", "Unverified prepaid card wallet flagged for repeated micro-structuring.", "Active", "admin", "AML Pattern Alert AML-2026-119"),
        ("M906462613", "Suspicious payment collector with mismatched corporate documentation.", "Inactive", "admin", "Compliance Hold CH-2026-003 (Resolved)"),
    ]

    for dest_id, reason, status, added_by, evidence in demo_watchlist:
        cur.execute("""
        INSERT INTO fraud_watchlist (dest_account_id, reason, status, added_by, added_date, evidence_note)
        VALUES (?, ?, ?, ?, ?, ?);
        """, (dest_id, reason, status, added_by, "2026-10-15", evidence))

    # 3. Seed Customers, Transactions, and History from sample_transactions.csv
    if Path(SAMPLE_DATASET_PATH).exists():
        df_sample = pd.read_csv(SAMPLE_DATASET_PATH)
    else:
        conn.commit()
        conn.close()
        return

    # Select ~50 balanced transactions: include the known fraud cases plus various types
    df_fraud = df_sample[df_sample["isFraud"] == 1].head(10)
    df_legit = df_sample[df_sample["isFraud"] == 0].head(40)
    df_selected = pd.concat([df_fraud, df_legit]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    seeded_customers = set()

    for idx, row in df_selected.iterrows():
        orig_acc = str(row["nameOrig"])
        dest_acc = str(row["nameDest"])
        tx_type = str(row["type"])
        amount = float(row["amount"])
        step = int(row["step"])
        is_fraud_label = int(row["isFraud"])

        # Customer Profile
        if orig_acc not in seeded_customers:
            cust_data = _deterministic_customer(orig_acc, idx)
            # If transaction amount is very high (fraud), ensure baseline is lower so rule triggers
            if is_fraud_label == 1 and cust_data["baseline_avg_amount"] > amount / 5:
                cust_data["baseline_avg_amount"] = round(amount * 0.05, 2)

            cur.execute("""
            INSERT OR IGNORE INTO customers
            (customer_id, orig_account_id, display_name, masked_account, account_type,
             account_age_years, baseline_avg_amount, total_prior_txs, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                cust_data["customer_id"],
                cust_data["orig_account_id"],
                cust_data["display_name"],
                cust_data["masked_account"],
                cust_data["account_type"],
                cust_data["account_age_years"],
                cust_data["baseline_avg_amount"],
                cust_data["total_prior_txs"],
                cust_data["status"],
                now_iso,
            ))
            seeded_customers.add(orig_acc)

            # Seed 3-5 historical transactions for this customer (prior steps)
            cust_id = cust_data["customer_id"]
            hist_steps = [max(1, step - 120), max(1, step - 72), max(1, step - 24), max(1, step - 4)]
            for h_idx, h_step in enumerate(hist_steps):
                h_amt = round(cust_data["baseline_avg_amount"] * (0.8 + 0.1 * h_idx), 2)
                h_dest = f"M{100000000 + (idx * 37 + h_idx) % 900000000}"
                h_dest_name = SYNTHETIC_MERCHANT_NAMES[(idx + h_idx) % len(SYNTHETIC_MERCHANT_NAMES)]
                h_type = "PAYMENT" if h_idx % 2 == 0 else "CASH_OUT"
                cur.execute("""
                INSERT INTO transaction_history
                (customer_id, dest_account_id, dest_display_name, amount, tx_type, step, simulated_timestamp, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'Completed');
                """, (
                    cust_id,
                    h_dest,
                    h_dest_name,
                    h_amt,
                    h_type,
                    h_step,
                    _step_to_simulated_time(h_step),
                ))

        # Retrieve customer_id
        cur.execute("SELECT customer_id, baseline_avg_amount FROM customers WHERE orig_account_id = ?;", (orig_acc,))
        cust_row = cur.fetchone()
        cust_id = cust_row["customer_id"]
        baseline_avg = cust_row["baseline_avg_amount"]

        tx_id = f"TX-2026-{10000 + idx}"
        dest_display = _deterministic_dest_name(dest_acc)
        sim_time = _step_to_simulated_time(step)

        # Realistic demo status assignment
        # Note: Do NOT leak isFraud to the user, but initialize realistic queue states
        if idx in [0, 1]:
            # A couple of already-reviewed demo cases to populate reviewed status
            status = "Reviewed - Fraud" if is_fraud_label == 1 else "Reviewed - Legitimate"
            risk_priority = "HIGH" if is_fraud_label == 1 else "LOW"
        elif idx in [2, 3]:
            status = "Under Investigation"
            risk_priority = "HIGH" if (amount > baseline_avg * 3 or dest_acc in ["C670528365", "M430580116"]) else "MEDIUM"
        else:
            status = "Awaiting Review"
            if dest_acc in ["C670528365", "M430580116", "C998460910"] or amount > 200000:
                risk_priority = "HIGH"
            elif amount > baseline_avg * 3:
                risk_priority = "MEDIUM"
            else:
                risk_priority = "LOW"

        cur.execute("""
        INSERT INTO transactions
        (tx_id, customer_id, dest_account_id, dest_display_name, amount, tx_type, step, simulated_timestamp, status, risk_priority, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (
            tx_id,
            cust_id,
            dest_acc,
            dest_display,
            amount,
            tx_type,
            step,
            sim_time,
            status,
            risk_priority,
            now_iso,
        ))

        # If already reviewed, add feedback record
        if status.startswith("Reviewed"):
            dec = "Fraud" if "Fraud" in status else "Legitimate"
            notes = ("Confirmed fraudulent diversion following watchlist match and atypical transfer amount."
                     if dec == "Fraud" else "Verified genuine recurring customer settlement.")
            cur.execute("""
            INSERT INTO investigation_feedback
            (tx_id, analyst_id, analyst_name, decision, notes, model_used, original_prediction, rule_results_summary, created_at)
            VALUES (?, 'analyst', 'Senior Fraud Analyst', ?, ?, 'Random Forest (Champion)', ?, 'Rule Engine Verification Passed', ?);
            """, (tx_id, dec, notes, f"Class {is_fraud_label}", now_iso))

    conn.commit()
    conn.close()


def ensure_demo_accounts_synced() -> None:
    """
    Safely syncs only the demo accounts ('admin' and 'analyst') to match the default demonstration
    passwords (Admin@123 and Analyst@123) if their stored salted hash does not already match.
    Never touches user-created or non-demo staff accounts.
    Stores only salted PBKDF2-HMAC-SHA256 hashes; never stores plaintext passwords.
    """
    conn = get_db_connection()
    cur = conn.cursor()
    
    # 1. Check admin account
    cur.execute("SELECT id, password_hash, salt FROM staff_users WHERE username = 'admin';")
    admin_row = cur.fetchone()
    if admin_row:
        if not verify_password(DEFAULT_ADMIN_PASSWORD, admin_row["password_hash"], admin_row["salt"]):
            h, s = hash_password(DEFAULT_ADMIN_PASSWORD)
            cur.execute("UPDATE staff_users SET password_hash = ?, salt = ? WHERE username = 'admin';", (h, s))
    else:
        h, s = hash_password(DEFAULT_ADMIN_PASSWORD)
        cur.execute("""
        INSERT INTO staff_users (username, password_hash, salt, full_name, role, is_active, created_at)
        VALUES ('admin', ?, ?, 'System Administrator', 'admin', 1, ?);
        """, (h, s, datetime.now().isoformat()))

    # 2. Check analyst account
    cur.execute("SELECT id, password_hash, salt FROM staff_users WHERE username = 'analyst';")
    analyst_row = cur.fetchone()
    if analyst_row:
        if not verify_password(DEFAULT_ANALYST_PASSWORD, analyst_row["password_hash"], analyst_row["salt"]):
            h, s = hash_password(DEFAULT_ANALYST_PASSWORD)
            cur.execute("UPDATE staff_users SET password_hash = ?, salt = ? WHERE username = 'analyst';", (h, s))
    else:
        h, s = hash_password(DEFAULT_ANALYST_PASSWORD)
        cur.execute("""
        INSERT INTO staff_users (username, password_hash, salt, full_name, role, is_active, created_at)
        VALUES ('analyst', ?, ?, 'Senior Fraud Analyst', 'analyst', 1, ?);
        """, (h, s, datetime.now().isoformat()))

    conn.commit()
    conn.close()


# Automatically initialize on module import
init_database()
seed_database(force_reseed=False)
ensure_demo_accounts_synced()

