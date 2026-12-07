"""
Authentication and Role-Based Access Control (RBAC) Module for FraudVision AI.
Provides local secure password verification, Streamlit session handling,
and staff account management without storing or exposing plaintext credentials.
"""

from datetime import datetime
from typing import Optional, Dict, Any, Tuple, List
import streamlit as st

from src.database import (
    get_db_connection,
    hash_password,
    verify_password,
)


def log_audit_event(staff_username: str, action: str, target_type: str, target_id: str, details: str) -> None:
    """Records an audit event in the audit_logs table."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO audit_logs (staff_username, action, target_type, target_id, details, timestamp)
    VALUES (?, ?, ?, ?, ?, ?);
    """, (staff_username, action, target_type, target_id, details, datetime.now().isoformat()))
    conn.commit()
    conn.close()


def authenticate_user(username: str, password: str) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """
    Authenticates staff credentials against the SQLite database.
    Returns (success, user_dict_or_None, message).
    """
    if not username or not password:
        return False, None, "Username and password cannot be empty."

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT id, username, password_hash, salt, full_name, role, is_active, created_at
    FROM staff_users
    WHERE username = ?;
    """, (username.strip().lower(),))
    row = cur.fetchone()
    conn.close()

    if not row:
        return False, None, "Invalid credentials. Please verify your demo username and password."

    if not row["is_active"]:
        return False, None, "This staff account is currently deactivated. Contact the Administrator."

    # Verify salted hash
    is_valid = verify_password(password, row["password_hash"], row["salt"])
    if not is_valid:
        log_audit_event(username, "LOGIN_FAILED", "staff_users", username, "Failed authentication attempt.")
        return False, None, "Invalid credentials. Please verify your demo username and password."

    user_info = {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "role": row["role"],
        "created_at": row["created_at"],
    }

    log_audit_event(row["username"], "STAFF_LOGIN", "staff_users", str(row["id"]), f"Staff session authenticated for role: {row['role']}.")
    return True, user_info, "Authentication successful."


def login_session(user_info: Dict[str, Any]) -> None:
    """Sets the authenticated user in Streamlit session state."""
    st.session_state["authenticated_user"] = user_info


def logout_session() -> None:
    """Clears the authenticated user and associated session state."""
    user = get_current_user()
    if user:
        log_audit_event(user["username"], "STAFF_LOGOUT", "staff_users", str(user.get("id")), "Staff logged out.")
    st.session_state.pop("authenticated_user", None)
    st.session_state.pop("active_tx_id", None)
    st.session_state.pop("current_scan_result", None)
    st.session_state.pop("login_username", None)
    st.session_state.pop("login_password", None)
    st.session_state["active_nav_tab"] = "📊 Transaction Monitor"


def get_current_user() -> Optional[Dict[str, Any]]:
    """Retrieves the currently logged-in staff member or None."""
    return st.session_state.get("authenticated_user")


def is_authenticated() -> bool:
    """Returns True if a staff member is currently logged in."""
    return st.session_state.get("authenticated_user") is not None


def is_admin() -> bool:
    """Returns True if the current user has the Administrator role."""
    user = get_current_user()
    return user is not None and user.get("role") == "admin"


def is_analyst() -> bool:
    """Returns True if the current user has the Fraud Analyst role."""
    user = get_current_user()
    return user is not None and user.get("role") in ["analyst", "admin"]


def list_staff_users() -> List[Dict[str, Any]]:
    """Returns all staff accounts (passwords and salts omitted)."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
    SELECT id, username, full_name, role, is_active, created_at
    FROM staff_users
    ORDER BY id ASC;
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def create_new_staff_user(username: str, password: str, full_name: str, role: str, created_by: str) -> Tuple[bool, str]:
    """Creates a new staff account with salted PBKDF2 hash (Admin only)."""
    username = username.strip().lower()
    full_name = full_name.strip()
    if not username or len(username) < 3:
        return False, "Username must be at least 3 characters."
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters."
    if role not in ["admin", "analyst"]:
        return False, "Role must be 'admin' or 'analyst'."

    pwd_hash, salt = hash_password(password)
    now_iso = datetime.now().isoformat()

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
        INSERT INTO staff_users (username, password_hash, salt, full_name, role, is_active, created_at)
        VALUES (?, ?, ?, ?, ?, 1, ?);
        """, (username, pwd_hash, salt, full_name, role, now_iso))
        conn.commit()
    except Exception as e:
        conn.close()
        return False, f"Username '{username}' already exists or database error: {e}"

    conn.close()
    log_audit_event(created_by, "CREATE_STAFF_USER", "staff_users", username, f"Created staff user {username} with role {role}.")
    return True, f"Staff user '{username}' ({role}) created successfully."
