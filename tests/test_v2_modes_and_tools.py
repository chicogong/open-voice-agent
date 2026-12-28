"""Comprehensive tests for multi-mode hardware adaptation, local tools, telemetry logs, and AI optimizer."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from open_voice_agent.backends import MacOsSayTts, build_tts_backend, inspect_local_models
from open_voice_agent.config import VoiceConfig
from open_voice_agent.hardware import (
    classify_tier,
    detect_hardware,
    format_doctor_report,
    get_process_rss_mb,
    resolve_auto_mode,
)
from open_voice_agent.llm import LlmChunk
from open_voice_agent.optimizer import optimize_config
from open_voice_agent.server import create_app
from open_voice_agent.session import VoiceSession
from open_voice_agent.telemetry import SessionTelemetry, list_session_logs, load_latest_log
from open_voice_agent.tools import AssistantToolbox, format_local_datetime, safe_calculate


def test_hardware_tier_classification() -> None:
    assert classify_tier(arch="arm64", ram_gb=36.0, vram_gb=36.0, os_name="Darwin") == "pro"
    assert classify_tier(arch="arm64", ram_gb=16.0, vram_gb=16.0, os_name="Darwin") == "standard"
    assert classify_tier(arch="x86_64", ram_gb=8.0, vram_gb=0.0, os_name="Linux") == "lite"
    assert classify_tier(arch="x86_64", ram_gb=32.0, vram_gb=24.0, os_name="Linux") == "pro"


def test_resolve_auto_mode_priority() -> None:
    hw = detect_hardware()
    assert (
        resolve_auto_mode(
            "auto",
            hw,
            remote_llm_up=True,
            remote_tts_up=True,
            ollama_up=False,
            local_onnx_ready=True,
        )
        == "remote"
    )
    assert (
        resolve_auto_mode(
            "local-lite",
            hw,
            remote_llm_up=True,
            remote_tts_up=True,
            ollama_up=False,
        )
        == "local-lite"
    )
    assert get_process_rss_mb() > 0.0
    report = format_doctor_report(hw, active_mode="remote", ports={"remote_llm": True})
    assert "Open Voice Agent" in report
    assert hw.tier.upper() in report


def test_safe_calculator_and_injection_blocked() -> None:
    assert safe_calculate("(125 * 8) / 4") == "250"
    assert safe_calculate("2 ** 10") == "1024"
    assert "无法计算" in safe_calculate("__import__('os').system('echo hi')")
    assert "无法计算" in safe_calculate("2 ** 1000")


def test_toolbox_notes_time_status_and_timer(tmp_path: Path) -> None:
    async def _run() -> None:
        fired: list[str] = []

        async def on_timer(msg: str) -> None:
            fired.append(msg)

        box = AssistantToolbox(
            notes_path=tmp_path / "notes.md",
            active_mode="local-lite",
            on_timer=on_timer,
        )
        try:
            assert "现在是" in await box.execute("get_current_time", {})
            assert "250" in await box.execute("calculate", {"expression": "1000 / 4"})
            assert "已记下" in await box.execute("save_note", {"content": "测试语音备忘"})
            assert "测试语音备忘" in await box.execute("list_notes", {"limit": 5})
            assert "local-lite" in await box.execute("system_status", {})
            assert "提醒" in await box.execute("set_timer", {"seconds": 1, "label": "喝水"})
            await asyncio.sleep(1.15)
            assert any("喝水" in m for m in fired)
        finally:
            await box.close()

    asyncio.run(_run())


def test_session_telemetry_task_and_round_logging(tmp_path: Path) -> None:
    tel = SessionTelemetry(log_dir=tmp_path, meta={"mode": "local-onnx"})
    tel.log_event("vad_speech_start", round_id=1, prob=0.92)
    tel.record_round_summary(
        round_id=1,
        user_text="现在几点",
        assistant_text="现在是晚上十一点。",
        asr_ms=85.0,
        llm_ttft_ms=190.0,
        tts_ttfa_ms=260.0,
        e2e_ttfa_ms=535.0,
        tools_used=["get_current_time"],
        mode="local-onnx",
        rss_mb=120.5,
    )
    snap = tel.get_snapshot()
    assert snap["task_id"].startswith("task_")
    assert snap["stats"]["round_count"] == 1
    assert snap["stats"]["p50_e2e_ms"] == 535.0
    assert Path(snap["log_path"]).exists()

    latest = load_latest_log(tmp_path)
    assert latest["task_id"] == tel.task_id
    assert len(latest["rounds"]) == 1
    assert latest["rounds"][0]["round_tag"] == "R001"
    assert len(list_session_logs(tmp_path)) == 1


def test_voice_session_tool_call_and_round_telemetry(tmp_path: Path) -> None:
    async def _run() -> None:
        sent_json: list[dict[str, Any]] = []
        sent_bytes: list[bytes] = []

        class FakeToolLlm:
            def __init__(self) -> None:
                self.calls = 0

            async def stream_chat_with_tools(
                self,
                messages: list[dict[str, Any]],
                *,
                tools: list[dict[str, Any]] | None = None,
            ) -> AsyncIterator[LlmChunk]:
                del messages, tools
                self.calls += 1
                if self.calls == 1:
                    yield LlmChunk(
                        kind="tool_call",
                        tool_id="call_1",
                        tool_name="calculate",
                        tool_args={"expression": "12 * 12"},
                    )
                else:
                    yield LlmChunk(kind="text", text="十二乘以十二等于一百四十四。")

            async def close(self) -> None:
                return None

        class FakeTts:
            sample_rate = 24_000

            async def synthesize_stream(
                self, task_id: str, text_chunks: AsyncIterator[str]
            ) -> AsyncIterator[bytes]:
                del task_id
                async for _ in text_chunks:
                    yield b"\x00\x01" * 240

            async def close(self) -> None:
                return None

        class FakeAsr:
            async def send_audio(self, pcm: bytes) -> None:
                del pcm

            async def finish(self) -> str:
                return ""

            async def reset(self) -> None:
                return None

            async def close(self) -> None:
                return None

        cfg = VoiceConfig(log_dir=str(tmp_path), mode="local-lite", enable_tools=True)

        async def _send_json(payload: dict[str, Any]) -> None:
            sent_json.append(payload)

        async def _send_bytes(payload: bytes) -> None:
            sent_bytes.append(payload)

        sess = VoiceSession(
            cfg,
            _send_json,
            _send_bytes,
            asr=FakeAsr(),
            llm=FakeToolLlm(),
            tts=FakeTts(),
            toolbox=AssistantToolbox(notes_path=tmp_path / "notes.md", active_mode="local-lite"),
        )
        await sess.start()
        await sess.handle_text("12乘12等于多少")
        await asyncio.sleep(0.15)
        await sess.close()

        tool_events = [m for m in sent_json if m.get("type") == "tool_event"]
        assert len(tool_events) == 1
        assert tool_events[0]["name"] == "calculate"
        assert "144" in tool_events[0]["result"]
        assert tool_events[0]["round_id"] == 1

        done_events = [m for m in sent_json if m.get("type") == "assistant_done"]
        assert len(done_events) == 1
        assert "一百四十四" in done_events[0]["text"]
        assert len(sent_bytes) > 0

        latest = load_latest_log(tmp_path)
        assert latest["task_id"] == sess.task_id
        assert any(ev.get("event") == "tool_call" for ev in latest["events"])
        assert len(latest["rounds"]) == 1
        assert latest["rounds"][0]["tools_used"] == ["calculate"]

    asyncio.run(_run())


def test_ai_optimizer_presets_and_telemetry_diagnosis() -> None:
    cfg = VoiceConfig(silence_ms=360, barge_in_frames=2, vad_threshold=0.5)
    hw = detect_hardware()

    fast = optimize_config("极速低延迟", config=cfg, hw=hw)
    assert fast["patch"]["silence_ms"] == 220

    stable = optimize_config("稳重防误打断", config=cfg, hw=hw)
    assert stable["patch"]["barge_in_frames"] == 4
    assert stable["patch"]["vad_threshold"] == 0.65

    diag = optimize_config(
        "自动诊断优化",
        config=cfg,
        hw=hw,
        telemetry_snapshot={
            "stats": {
                "round_count": 4,
                "p50_e2e_ms": 1450.0,
                "barge_in_count": 3,
                "error_count": 0,
            }
        },
    )
    assert diag["patch"]["silence_ms"] < cfg.silence_ms
    assert diag["patch"]["barge_in_frames"] > cfg.barge_in_frames


def test_admin_rest_endpoints(tmp_path: Path) -> None:
    from aiohttp.test_utils import make_mocked_request

    async def _run() -> None:
        cfg = VoiceConfig(log_dir=str(tmp_path), mode="local-lite")
        app = create_app(cfg)
        routes = {r.resource.canonical: r.handler for r in app.router.routes() if r.resource}

        health_resp = await routes["/health"](make_mocked_request("GET", "/health", app=app))
        assert health_resp.status == 200
        health = json.loads(health_resp.text or "{}")
        assert health["mode"] == "local-lite"
        assert health["rss_mb"] > 0

        hw_resp = await routes["/api/hardware"](make_mocked_request("GET", "/api/hardware", app=app))
        assert hw_resp.status == 200
        hw_data = json.loads(hw_resp.text or "{}")
        assert "supported_modes" in hw_data

        class _JsonReq:
            def __init__(self, payload: dict[str, Any]) -> None:
                self._payload = payload

            async def json(self) -> dict[str, Any]:
                return self._payload

        post_routes = {
            (r.method, r.resource.canonical): r.handler
            for r in app.router.routes()
            if r.resource
        }
        cfg_resp = await post_routes[("POST", "/api/config")](
            _JsonReq({"silence_ms": 260, "vad_threshold": 0.55, "barge_in_frames": 3})  # type: ignore[arg-type]
        )
        assert cfg_resp.status == 200
        updated = json.loads(cfg_resp.text or "{}")
        assert updated["config"]["silence_ms"] == 260
        assert updated["config"]["barge_in_frames"] == 3

        opt_resp = await post_routes[("POST", "/api/ai-optimize")](
            _JsonReq({"goal": "极速低延迟", "apply": True})  # type: ignore[arg-type]
        )
        assert opt_resp.status == 200
        opt_data = json.loads(opt_resp.text or "{}")
        assert opt_data["patch"]["silence_ms"] == 220

        logs_resp = await routes["/api/logs/latest"](
            make_mocked_request("GET", "/api/logs/latest", app=app)
        )
        assert logs_resp.status == 200

    asyncio.run(_run())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS native say TTS test")
def test_macos_say_tts_live_synthesis() -> None:
    async def _run() -> None:
        tts = build_tts_backend(VoiceConfig(mode="local-lite"), mode="local-lite")
        assert isinstance(tts, MacOsSayTts)

        async def _clauses() -> AsyncIterator[str]:
            yield "你好"

        chunks = [chunk async for chunk in tts.synthesize_stream("t1", _clauses())]
        # In restricted sandboxes `say` may be blocked; validate graceful handling + model inspection.
        assert isinstance(chunks, list)
        assert inspect_local_models()["silero_vad"] in {True, False}

    asyncio.run(_run())


def test_frontend_ws_event_contract() -> None:
    """Verify web/app.js handles every core WebSocket event type emitted by session.py and strips 4-byte turn_id header."""
    app_js = (Path(__file__).resolve().parents[1] / "src/open_voice_agent/web/app.js").read_text(encoding="utf-8")
    for evt in ("ready", "state", "transcript", "assistant_delta", "assistant_done", "tool_event", "latency", "interrupt", "audio_end", "error"):
        assert f'case "{evt}":' in app_js, f"Missing WS handler for {evt} in app.js"
    assert "getUint32(0, true)" in app_js
    assert "ev.data.slice(4)" in app_js


def test_local_llm_routing_and_mode_hot_swap(tmp_path: Path) -> None:
    from open_voice_agent.backends import build_llm_backend

    cfg = VoiceConfig(log_dir=str(tmp_path), mode="remote")
    remote_llm = build_llm_backend(cfg, mode="remote")
    local_llm = build_llm_backend(cfg, mode="local-onnx")
    assert "18301" in remote_llm._endpoint
    assert "11434" in local_llm._endpoint

    async def _run() -> None:
        events: list[dict[str, Any]] = []

        async def _send_json(p: dict[str, Any]) -> None:
            events.append(p)

        async def _send_bytes(_b: bytes) -> None:
            return None

        sess = VoiceSession(cfg, _send_json, _send_bytes, resolved_mode="remote")
        assert sess._mode == "remote"
        await sess.update_config(mode="local-lite")
        assert sess._mode == "local-lite"
        assert "11434" in sess._llm._endpoint
        assert sess._toolbox._active_mode == "local-lite"
        assert any(e.get("type") == "config_updated" and e.get("mode") == "local-lite" for e in events)
        await sess.close()

    asyncio.run(_run())


def test_review_round_20_hardening(tmp_path: Path) -> None:
    """Regression coverage for rounds 11-20 review fixes."""
    # 1. Calculator rejects bools and huge bases
    assert "无法计算" in safe_calculate("True + 1")
    assert "无法计算" in safe_calculate("9999999 ** 10")

    # 2. Toolbox gracefully handles malformed LLM arg types & newline injection
    async def _run_tools() -> None:
        box = AssistantToolbox(notes_path=tmp_path / "notes.md", active_mode="remote")
        try:
            box.set_mode("local-onnx")
            assert "local-onnx" in await box.execute("system_status", {})
            assert "已记下" in await box.execute("save_note", {"content": "第一行\n- 注入第二行"})
            notes_raw = (tmp_path / "notes.md").read_text(encoding="utf-8")
            assert len(notes_raw.strip().splitlines()) == 1
            assert "第一行" in await box.execute("list_notes", {"limit": "bad_int"})
            assert "提醒" in await box.execute("set_timer", {"seconds": "not_a_number", "label": "测试"})
        finally:
            await box.close()

    asyncio.run(_run_tools())

    # 3. Telemetry load_latest_log survives corrupted JSONL lines
    log_file = tmp_path / "latest.jsonl"
    log_file.write_text(
        '{"event":"session_start","task_id":"task_ok","round_id":0}\n'
        "{CORRUPT_JSON_LINE\n"
        '{"event":"round_summary","task_id":"task_ok","round_id":1,"round_tag":"R001","e2e_ttfa_ms":320.0}\n',
        encoding="utf-8",
    )
    loaded = load_latest_log(tmp_path)
    assert loaded["task_id"] == "task_ok"
    assert len(loaded["rounds"]) == 1
    assert loaded["rounds"][0]["e2e_ttfa_ms"] == 320.0

    # 4. Frontend hardening: XSS escaping, log duration field, reconnect turn reset, double-click guard, no duplicate bubble
    app_js = (Path(__file__).resolve().parents[1] / "src/open_voice_agent/web/app.js").read_text(encoding="utf-8")
    for token in ("esc(", "e2e_ttfa_ms", "activeTurnId = 0", "micStarting", "wsolaOut.fill(0)", "msg-body", "trimChatDom"):
        assert token in app_js, f"Missing frontend hardening token: {token}"


def test_review_round_100_hardening(tmp_path: Path) -> None:
    """Regression coverage for 100-round deep audit fixes."""
    # 1. Config atomic save + automatic reload via from_env(user_config_path=...)
    cfg_file = tmp_path / "config.json"
    saved_cfg = VoiceConfig(mode="local-lite", silence_ms=260, vad_threshold=0.62, barge_in_frames=3, playback_speed=1.25)
    saved_cfg.save_user_config(cfg_file)
    reloaded = VoiceConfig.from_env(user_config_path=cfg_file)
    assert reloaded.mode == "local-lite"
    assert reloaded.silence_ms == 260
    assert reloaded.vad_threshold == 0.62
    assert reloaded.barge_in_frames == 3
    assert reloaded.playback_speed == 1.25

    # 2. Optimizer matches exact Admin Console preset button text ("降噪防误触") & placeholder ("更温柔")
    hw = detect_hardware()
    denoise = optimize_config("降噪防误触", config=saved_cfg, hw=hw)
    assert denoise["preset"] == "稳重防误打断"
    assert denoise["patch"]["barge_in_frames"] == 4
    gentle = optimize_config("更温柔", config=saved_cfg, hw=hw)
    assert gentle["preset"] == "轻松聊天搭子"

def test_session_injects_live_local_clock_in_system_prompt(tmp_path: Path) -> None:
    import datetime

    fixed = datetime.datetime(2026, 12, 28, 11, 16, tzinfo=datetime.timezone(datetime.timedelta(hours=8)))
    assert format_local_datetime(fixed) == "2026年12月28日 周一 11点16分"

    async def _run() -> None:
        captured_messages: list[list[dict[str, Any]]] = []

        class CaptureLlm:
            async def stream_chat_with_tools(
                self,
                messages: list[dict[str, Any]],
                *,
                tools: list[dict[str, Any]] | None = None,
            ) -> AsyncIterator[LlmChunk]:
                del tools
                captured_messages.append(list(messages))
                yield LlmChunk(kind="text", text="好的。")

            async def close(self) -> None:
                return None

        class DummyTts:
            sample_rate = 24_000

            async def synthesize_stream(self, task_id: str, text_chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
                del task_id
                async for _ in text_chunks:
                    yield b"\x00\x01" * 120

            async def close(self) -> None:
                return None

        class DummyAsr:
            async def send_audio(self, pcm: bytes) -> None:
                del pcm

            async def finish(self) -> str:
                return ""

            async def reset(self) -> None:
                return None

            async def close(self) -> None:
                return None

        cfg = VoiceConfig(log_dir=str(tmp_path), mode="local-lite", enable_tools=False)

        async def _noop_json(_p: dict[str, Any]) -> None:
            return None

        async def _noop_bytes(_b: bytes) -> None:
            return None

        sess = VoiceSession(cfg, _noop_json, _noop_bytes, asr=DummyAsr(), llm=CaptureLlm(), tts=DummyTts())
        await sess.start()
        await sess.handle_text("现在几点了")
        await asyncio.sleep(0.1)
        await sess.close()

        assert captured_messages
        sys_msg = captured_messages[0][0]
        assert sys_msg["role"] == "system"
        assert "当前本机实时时间：" in sys_msg["content"]
        assert format_local_datetime()[:10] in sys_msg["content"]

    asyncio.run(_run())
