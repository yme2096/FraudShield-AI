"""Optional browser smoke test: requires playwright and a running server."""
import os
from pathlib import Path
from tempfile import gettempdir
from playwright.sync_api import sync_playwright, expect
URL=os.getenv("FRAUDSHIELD_URL","http://127.0.0.1:8000")
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH") or None,headless=True,args=["--no-sandbox"])
    page=browser.new_page(viewport={"width":1440,"height":1000})
    errors=[]
    page.on("pageerror",lambda error: errors.append(str(error)))
    page.goto(URL)
    expect(page.locator("#connection")).to_have_text("Model online")
    expect(page.locator("#model")).not_to_have_text("—")
    expect(page.locator("#model-rows tr")).to_have_count(4)
    page.locator("#routine").click()
    page.locator("#submit").click()
    expect(page.locator("#decision")).to_have_text("Not flagged")
    expect(page.locator("#effects .effect")).to_have_count(5)
    page.locator("#elevated").click()
    page.locator("#submit").click()
    expect(page.locator("#decision")).to_have_text("Review suggested")
    expect(page.locator("#history-rows tr")).to_have_count(2)
    page.locator("#clear").click()
    expect(page.locator("#history-rows")).to_contain_text("No transactions analyzed")
    page.screenshot(path=str(Path(gettempdir())/"fraudshield-desktop.png"),full_page=True)
    page.set_viewport_size({"width":390,"height":844})
    page.reload()
    expect(page.locator("#connection")).to_have_text("Model online")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Horizontal page overflow"
    page.locator("#elevated").click()
    page.locator("#submit").click()
    expect(page.locator("#decision")).to_have_text("Review suggested")
    page.screenshot(path=str(Path(gettempdir())/"fraudshield-mobile.png"),full_page=True)
    assert not errors, errors
    browser.close()
    print("PASS: desktop and mobile dashboard, both presets, scoring, explanations, history and viewport.")
