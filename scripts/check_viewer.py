"""Check new saved CNN predictions in the offline Russian viewer."""
from pathlib import Path
import json

from playwright.sync_api import sync_playwright


if __name__ == "__main__":
    output = Path("artifacts/viewer_check")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1800})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto("http://127.0.0.1:8503", wait_until="networkidle")
        page.get_by_text("Самые уверенные ошибки модели", exact=True).wait_for(timeout=90000)
        page.locator('[data-testid="stMain"]').evaluate("el => el.scrollTop = 0")
        page.screenshot(path=str(output / "cnn_predictions.png"), full_page=True)
        exceptions = page.get_by_test_id("stException").all_text_contents()
        report = {"browser_errors": errors, "streamlit_exceptions": exceptions, "format": "evaluation_v2",
                  "source": "real WESAD held-out CNN predictions", "screenshot": str(output / "cnn_predictions.png")}
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        browser.close()
        if errors or exceptions:
            raise RuntimeError(report)
