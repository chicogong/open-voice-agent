import os
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not os.environ.get("OVA_RUN_BROWSER_E2E"), reason="OVA_RUN_BROWSER_E2E is not set"),
]


def test_fake_microphone_reaches_real_vad_and_renders_events() -> None:
    playwright = pytest.importorskip("playwright.sync_api")
    audio_path = Path(os.environ["OVA_BROWSER_AUDIO"])
    base_url = os.environ.get("OVA_BROWSER_URL", "http://127.0.0.1:8765")
    screenshot_path = os.environ.get("OVA_BROWSER_SCREENSHOT")
    console_errors: list[str] = []
    page_errors: list[str] = []

    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch(
            headless=True,
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                f"--use-file-for-fake-audio-capture={audio_path}",
            ],
        )
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()
        page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
        page.on("pageerror", lambda error: page_errors.append(str(error)))

        page.goto(base_url)
        page.wait_for_load_state("networkidle")
        playwright.expect(page.get_by_role("heading", name="听见每一次 开始与停顿")).to_be_visible()
        page.get_by_role("button", name="开始监听").click()
        playwright.expect(page.locator("#connectionStatus")).to_have_text("正在监听", timeout=15_000)
        playwright.expect(page.locator("#sampleRate")).to_contain_text("Hz")
        playwright.expect(page.locator("#eventList li:not(.empty-event)").first).to_be_visible(timeout=20_000)
        playwright.expect(page.locator("#eventList .event-end").first).to_be_visible(timeout=20_000)
        if os.environ.get("OVA_EXPECT_ASR"):
            playwright.expect(page.locator("#asrStatus")).to_have_text("ASR 在线")
            playwright.expect(page.locator("#transcriptList p").first).to_be_visible(timeout=20_000)
            assert page.locator("#transcriptList p").first.inner_text().strip()
        if os.environ.get("OVA_EXPECT_LLM"):
            playwright.expect(page.locator("#llmStatus")).to_have_class("asr-status enabled", timeout=15_000)
            playwright.expect(page.locator("#assistantList p").first).to_be_visible(timeout=30_000)
            assert page.locator("#assistantList p").first.inner_text().strip()
        if os.environ.get("OVA_EXPECT_TTS"):
            playwright.expect(page.locator("#ttsStatus")).to_have_class("asr-status enabled", timeout=15_000)
            playwright.expect(page.locator("#playedAudio")).not_to_have_text("0.00 s", timeout=30_000)
            playwright.expect(page.locator("#playedText")).not_to_have_text("—", timeout=30_000)
            playwright.expect(page.locator("#asrLatency")).not_to_have_text("—", timeout=30_000)
            playwright.expect(page.locator("#llmLatency")).not_to_have_text("—", timeout=30_000)
            playwright.expect(page.locator("#ttsLatency")).not_to_have_text("—", timeout=30_000)
            playwright.expect(page.locator("#playbackLatency")).not_to_have_text("—", timeout=30_000)
        playwright.expect(page.locator("#duration")).not_to_have_text("0.00 s")

        if screenshot_path:
            page.screenshot(path=screenshot_path, full_page=True)

        page.get_by_role("button", name="停止").click()
        playwright.expect(page.locator("#connectionStatus")).to_have_text("已停止", timeout=10_000)
        page.get_by_role("button", name="清空记录").click()
        playwright.expect(page.locator("#eventList .empty-event")).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        playwright.expect(page.get_by_role("button", name="开始监听")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert console_errors == []
        assert page_errors == []
        browser.close()
