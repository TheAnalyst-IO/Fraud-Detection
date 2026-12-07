"""
Playwright automated end-to-end browser verification for FraudVision AI Bank Prototype.
Exercises:
1. Staff Login Page
2. Analyst Authentication
3. Transaction Monitor Landing Dashboard (KPI cards + queue table)
4. Transaction Review Screen (Customer profile, details, history)
5. Scan Transaction (ML inference + Rules + Recommendation)
6. Investigation Feedback submission
7. Investigation Cases Audit Trail
8. Admin Authentication & Fraud Watchlist / Staff Management views
"""

import sys
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

SCREENSHOT_DIR = Path(r"C:\Users\ELCOT\.gemini\antigravity\brain\8769c640-f72f-4df4-8dac-609396f8f5cc\screenshots")
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

def run_verification():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        print("1. Navigating to http://localhost:8501...")
        page.goto("http://localhost:8501", timeout=30000)
        page.wait_for_selector("text=Staff Identification", timeout=15000)
        time.sleep(1)

        # Screenshot 1: Login Screen
        page.screenshot(path=str(SCREENSHOT_DIR / "bank_01_staff_login.png"))
        print("Captured bank_01_staff_login.png")

        # 2. Enter Analyst credentials
        print("2. Logging in as Analyst...")
        page.fill("input[placeholder='e.g. admin or analyst']", "analyst")
        page.fill("input[type='password']", "Analyst@123")
        page.click("button:has-text('Sign In to Monitoring Console')")
        page.wait_for_selector("text=Incoming Transaction Queue", timeout=15000)
        time.sleep(1.5)

        # Screenshot 2: Transaction Monitor Landing Page
        page.screenshot(path=str(SCREENSHOT_DIR / "bank_02_transaction_monitor.png"))
        print("Captured bank_02_transaction_monitor.png")

        # 3. Inspect a Transaction
        print("3. Opening first transaction inspection...")
        page.click("button:has-text('Inspect ➔')")
        page.wait_for_selector("text=Synthetic Customer Profile", timeout=15000)
        time.sleep(1)

        # Screenshot 3: Transaction Review & Customer Profile
        page.screenshot(path=str(SCREENSHOT_DIR / "bank_03_transaction_review.png"))
        print("Captured bank_03_transaction_review.png")

        # 4. Click Scan Transaction
        print("4. Executing Scan Transaction...")
        page.click("button:has-text('SCAN TRANSACTION')")
        page.wait_for_selector("text=Combined Fraud Analysis Result", timeout=15000)
        time.sleep(1)

        # Screenshot 4: Scan Result & Combined Analysis
        page.screenshot(path=str(SCREENSHOT_DIR / "bank_04_scan_result.png"))
        print("Captured bank_04_scan_result.png")

        # 5. Submit Investigation Feedback
        print("5. Submitting analyst investigation feedback...")
        page.fill("textarea[placeholder*='Enter detailed reason']", "Verified customer transfer against baseline parameters. Heuristic flags evaluated and documented.")
        page.click("button:has-text('Submit Investigation Decision')")
        time.sleep(2)

        # Screenshot 5: Feedback Submitted
        page.screenshot(path=str(SCREENSHOT_DIR / "bank_05_feedback_submitted.png"))
        print("Captured bank_05_feedback_submitted.png")

        # 6. Navigate to Investigation Cases
        print("6. Navigating to Investigation Cases...")
        page.click("label:has-text('📁 Investigation Cases')")
        page.wait_for_selector("text=Investigation Cases Repository", timeout=15000)
        time.sleep(1)

        # Screenshot 6: Investigation Cases
        page.screenshot(path=str(SCREENSHOT_DIR / "bank_06_investigation_cases.png"))
        print("Captured bank_06_investigation_cases.png")

        # 7. Logout and login as Admin
        print("7. Logging out and logging in as Admin...")
        page.click("button:has-text('Sign Out')")
        time.sleep(2)
        page.wait_for_selector("input[placeholder='e.g. admin or analyst']", timeout=15000)
        page.fill("input[placeholder='e.g. admin or analyst']", "admin")
        page.fill("input[type='password']", "Admin@123")
        page.click("button:has-text('Sign In to Monitoring Console')")
        time.sleep(2)
        page.wait_for_selector("text=System Administrator", timeout=15000)
        time.sleep(1)

        # 8. Check Fraud Watchlist
        print("8. Checking Fraud Watchlist...")
        page.click("label:has-text('🛡️ Fraud Watchlist')")
        page.wait_for_selector("text=Suspicious Recipient Watchlist", timeout=15000)
        time.sleep(1)

        # Screenshot 7: Fraud Watchlist
        page.screenshot(path=str(SCREENSHOT_DIR / "bank_07_fraud_watchlist.png"))
        print("Captured bank_07_fraud_watchlist.png")

        # 9. Check Staff & System (Admin Only)
        print("9. Checking Staff & System...")
        page.click("label:has-text('⚙️ Staff & System')")
        page.wait_for_selector("text=Staff Administration & System Architecture", timeout=15000)
        time.sleep(1)

        # Screenshot 8: Staff & System Architecture
        page.screenshot(path=str(SCREENSHOT_DIR / "bank_08_staff_and_system.png"))
        print("Captured bank_08_staff_and_system.png")

        browser.close()
        print("Verification complete! All 8 screenshots captured successfully.")

if __name__ == "__main__":
    run_verification()
