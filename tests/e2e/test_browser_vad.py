import os
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not os.environ.get("OVA_RUN_BROWSER_E2E"), reason="OVA_RUN_BROWSER_E2E is not set"),
]


def test_browser_audio_reaches_real_pipeline_and_renders_events() -> None:
    playwright = pytest.importorskip("playwright.sync_api")
    use_sample = bool(os.environ.get("OVA_BROWSER_USE_SAMPLE"))
    audio_path = Path(os.environ["OVA_BROWSER_AUDIO"]) if not use_sample else None
    base_url = os.environ.get("OVA_BROWSER_URL", "http://127.0.0.1:8765")
    screenshot_path = os.environ.get("OVA_BROWSER_SCREENSHOT")
    mock_mode = bool(os.environ.get("OVA_BROWSER_MOCK"))
    console_errors: list[str] = []
    page_errors: list[str] = []

    with playwright.sync_playwright() as runtime:
        launch_args = [
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
        ]
        if audio_path is not None:
            launch_args.append(f"--use-file-for-fake-audio-capture={audio_path}")
        browser = runtime.chromium.launch(
            headless=True,
            args=launch_args,
        )
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()
        page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
        page.on("pageerror", lambda error: page_errors.append(str(error)))

        page.goto(base_url)
        page.wait_for_load_state("networkidle")
        playwright.expect(page.get_by_role("heading", name="和 Nova 开始对话")).to_be_visible()
        if mock_mode:
            playwright.expect(page.get_by_test_id("mock-notice")).to_be_visible()
            playwright.expect(page.get_by_test_id("mock-notice")).to_contain_text("不调用真实 Provider")
        page.get_by_role("button", name="用示例音频测试" if use_sample else "开始对话").click()
        playwright.expect(page.locator("#connectionStatus")).to_have_text("正在监听", timeout=15_000)
        playwright.expect(page.locator("#sampleRate")).to_contain_text("Hz")
        playwright.expect(page.locator("#liveTranscript")).not_to_have_text("还没有听到你的声音", timeout=20_000)
        if not page.locator("#developerLab").evaluate("el => el.open"):
            page.locator("#developerLab > summary").click()
        playwright.expect(page.locator("#eventList li:not(.empty-event)").first).to_be_visible(timeout=20_000)
        playwright.expect(page.locator("#eventList .event-end").first).to_be_visible(timeout=20_000)
        if os.environ.get("OVA_EXPECT_ASR"):
            playwright.expect(page.locator("#asrStatus")).to_have_text("ASR 在线")
            page.locator(".conversation-history > summary").click()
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
        if mock_mode:
            playwright.expect(page.locator("#assistantList p")).to_have_count(1, timeout=30_000)
            page.get_by_test_id("sample-audio").click()
            playwright.expect(page.locator("#assistantList p")).to_have_count(2, timeout=30_000)
            page.get_by_test_id("audio-input").set_input_files(
                Path(__file__).parents[2] / "src/open_voice_agent/browser/sample-question.wav"
            )
            playwright.expect(page.locator("#assistantList p")).to_have_count(3, timeout=30_000)
        playwright.expect(page.locator("#duration")).not_to_have_text("0.00 s")

        if screenshot_path:
            page.screenshot(path=screenshot_path, full_page=True)

        page.get_by_test_id("stop-session").click()
        playwright.expect(page.locator("#connectionStatus")).to_have_text("已停止", timeout=10_000)
        page.get_by_role("button", name="清空").click()
        playwright.expect(page.locator("#eventList .empty-event")).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        playwright.expect(page.get_by_role("button", name="开始对话")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert console_errors == []
        assert page_errors == []
        browser.close()
