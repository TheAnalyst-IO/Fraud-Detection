import time
from playwright.sync_api import sync_playwright

def capture():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1365, "height": 768})
        page.goto("http://localhost:8505/", timeout=15000)
        time.sleep(3)
        page.screenshot(path="scratch/test_screenshot.png")
        print("Captured scratch/test_screenshot.png successfully!")
        browser.close()

if __name__ == "__main__":
    capture()

