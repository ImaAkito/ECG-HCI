"""Local browser smoke check with screenshot; requires a running live app."""
from pathlib import Path
import json

from playwright.sync_api import sync_playwright, expect


def main():
    output = Path("artifacts/ui_check")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1700}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto("http://127.0.0.1:8502", wait_until="networkidle")
        page.get_by_role("button", name="Создать / заменить сессию", exact=True).click()
        page.get_by_text("Рабочая HCI-адаптация: безопасная панель задач", exact=True).wait_for(timeout=60000)
        for step in range(1, 31):
            page.get_by_role("button", name="Один шаг", exact=True).click()
            expect(page.get_by_test_id("stMetricValue").nth(0)).to_have_text(f"{step}.0", timeout=60000)
        page.get_by_text("Качество последнего окна", exact=True).wait_for()
        page.locator('[data-testid="stMain"]').evaluate("element => element.scrollTop = 0")
        page.locator('[data-testid="stSidebarContent"]').evaluate("element => element.scrollTop = 0")
        page.screenshot(path=str(output / "live_app.png"), full_page=True)
        exceptions = page.locator('[data-testid="stException"]').all_text_contents()
        report = {"browser_errors": errors, "streamlit_exceptions": exceptions,
                  "processed_signal_seconds": 30, "completed_model_windows": 1,
                  "screenshot": str(output / "live_app.png"), "scope": "real WESAD replay UI"}
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        browser.close()
        if errors or exceptions:
            raise RuntimeError(report)


if __name__ == "__main__":
    main()
