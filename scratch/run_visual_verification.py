import os
import time
from playwright.sync_api import sync_playwright

os.makedirs("scratch/screenshots", exist_ok=True)

def run():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        # 1365 x 768 viewport at 100% browser zoom
        context = browser.new_context(viewport={"width": 1365, "height": 768}, device_scale_factor=1)
        page = context.new_page()

        print("Navigating to http://localhost:8501 ...")
        page.goto("http://localhost:8501", timeout=25000)
        page.wait_for_selector('button:has-text("Check Transaction")', timeout=15000)
        time.sleep(2)

        # 1. Screenshot of Initial Fraud Checker Page (Standby state)
        page.screenshot(path="scratch/screenshots/01_initial_fraud_checker.png", full_page=False)
        print("Captured 01_initial_fraud_checker.png")

        # 2. Trigger Check Transaction to capture Active Processing Console
        btn_check = page.locator('button:has-text("Check Transaction")')
        print("Clicking 'Check Transaction'...")
        btn_check.first.click()
        # Wait 2.0 seconds for animation to reach halfway (~2.0s out of 5.5s)
        time.sleep(2.0)
        page.screenshot(path="scratch/screenshots/02_active_processing_console.png", full_page=False)
        print("Captured 02_active_processing_console.png")

        # 3. Wait for 5.5s animation to finish naturally (6.5s) to capture Completed Result
        print("Waiting for 5.5s sequence to finish naturally...")
        time.sleep(6.5)
        page.screenshot(path="scratch/screenshots/03_completed_prediction_result.png", full_page=False)
        print("Captured 03_completed_prediction_result.png")

        # 4. Verify Skip Animation works immediately on a new transaction
        print("Testing a new transaction with Skip Animation...")
        # Change amount to 850000 and select TRANSFER
        # Select Large Transfer demonstration example or click Try a Sample Transaction
        expander = page.locator('text="See a Real-World Fraud Example"')
        if expander.count() > 0:
            expander.first.click()
            time.sleep(1)
            btn_sample = page.locator('button:has-text("Try a Sample Transaction")')
            if btn_sample.count() > 0:
                print("Clicking 'Try a Sample Transaction'...")
                btn_sample.first.click()
                time.sleep(1.0)
                # Now click Skip Animation
                btn_skip = page.locator('button:has-text("Skip animation")')
                if btn_skip.count() > 0:
                    print("Clicking Skip animation...")
                    btn_skip.first.click()
                    time.sleep(1.5)
                    page.screenshot(path="scratch/screenshots/05_skip_animation_result.png", full_page=False)
                    print("Captured 05_skip_animation_result.png")

        # 5. Switch to Model Performance page
        print("Switching to Model Performance...")
        nav_perf = page.locator('div[role="radiogroup"] label').filter(has_text="Model Performance").first
        if nav_perf.count() > 0:
            nav_perf.click(force=True)
            time.sleep(2.5)
            page.screenshot(path="scratch/screenshots/04_model_performance.png", full_page=False)
            print("Captured 04_model_performance.png")

        # Check for any error alerts on the page
        errors = page.locator('div[data-testid="stException"]').all()
        print(f"Exception elements on page: {len(errors)}")
        if len(errors) > 0:
            for i, err in enumerate(errors):
                print(f"Error {i}: {err.inner_text()}")

        browser.close()
        print("Visual verification completed successfully!")

if __name__ == "__main__":
    run()
