from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1365, "height": 768})
    page.goto("http://localhost:8501")
    page.wait_for_timeout(3000)
    labels = page.locator('div[role="radiogroup"] label').all()
    print("Found labels:", len(labels))
    for i, l in enumerate(labels):
        print(f"Label {i}: text='{l.inner_text()}', is_visible={l.is_visible()}, bbox={l.bounding_box()}")
    
    # Try clicking the second label with force=True
    print("Clicking second label with force=True...")
    labels[1].click(force=True)
    page.wait_for_timeout(3000)
    page.screenshot(path="scratch/screenshots/04_model_performance.png")
    print("New url/title after click, radio text:", page.locator('div[role="radiogroup"]').inner_text())
    browser.close()
