"""Unit tests for StreamingAsr, StreamingLlm, SentenceChunker, and optimize_config."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from open_voice_agent.asr import StreamingAsr
from open_voice_agent.backends import LocalKokoroTts, default_onnx_threads
from open_voice_agent.config import VoiceConfig
from open_voice_agent.hardware import HardwareProfile
from open_voice_agent.llm import LlmChunk, SentenceChunker, StreamingLlm, clean_for_speech
from open_voice_agent.optimizer import optimize_config
from open_voice_agent.session import VoiceSession

# ---------------------------------------------------------------------------
# StreamingAsr tests
# ---------------------------------------------------------------------------

@dataclass
class _FakeWsMsg:
    type: aiohttp.WSMsgType
    data: Any


class _FakeAsrWs:
    def __init__(self, messages: list[_FakeWsMsg], *, raise_after: Exception | None = None) -> None:
        self._messages = list(messages)
        self._raise_after = raise_after
        self.closed = False
        self.sent_bytes: list[bytes] = []
        self.sent_str: list[str] = []

    def __aiter__(self) -> _FakeAsrWs:
        return self

    async def __anext__(self) -> _FakeWsMsg:
        if self._messages:
            return self._messages.pop(0)
        if self._raise_after is not None:
            exc, self._raise_after = self._raise_after, None
            raise exc
        raise StopAsyncIteration

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def send_str(self, data: str) -> None:
        self.sent_str.append(data)

    async def close(self) -> None:
        self.closed = True


class _FakeClientSession:
    def __init__(self, ws: _FakeAsrWs) -> None:
        self._ws = ws
        self.closed = False
        self.connect_calls = 0

    async def ws_connect(self, url: str, *, heartbeat: float = 20.0) -> _FakeAsrWs:
        self.connect_calls += 1
        return self._ws

    async def close(self) -> None:
        self.closed = True


def test_streaming_asr_connect_read_partial_final_reset_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        partials: list[str] = []

        async def on_partial(text: str) -> None:
            partials.append(text)

        ws = _FakeAsrWs(
            [
                _FakeWsMsg(aiohttp.WSMsgType.BINARY, b"\x00\x01"),
                _FakeWsMsg(aiohttp.WSMsgType.TEXT, "not-valid-json"),
                _FakeWsMsg(aiohttp.WSMsgType.TEXT, json.dumps({"type": "partial", "utterance_id": 99, "text": "stale"})),
                _FakeWsMsg(aiohttp.WSMsgType.TEXT, json.dumps({"type": "partial", "utterance_id": 1, "text": "你好"})),
                _FakeWsMsg(aiohttp.WSMsgType.TEXT, json.dumps({"type": "partial", "utterance_id": 1, "text": "你好"})),
                _FakeWsMsg(aiohttp.WSMsgType.TEXT, json.dumps({"type": "final", "utterance_id": 1, "text": "你好世界"})),
            ]
        )
        fake_session = _FakeClientSession(ws)
        monkeypatch.setattr(aiohttp, "ClientSession", lambda *a, **kw: fake_session)

        asr = StreamingAsr(VoiceConfig().asr_url, finish_timeout_s=0.5, on_partial=on_partial)
        asr._final_queue.put_nowait("leftover")

        await asr.send_audio(b"")  # empty no-op
        await asr.send_audio(b"\x01\x02" * 16)  # triggers auto-connect
        await asr.connect()  # idempotent when already open
        assert fake_session.connect_calls == 1
        assert len(ws.sent_bytes) == 1

        final_text = await asr.finish()
        assert final_text == "你好世界"
        assert partials == ["你好"]

        asr._final_queue.put_nowait("stale-item")
        await asr.reset()
        assert asr._utterance_id == 2
        assert asr._final_queue.empty()
        assert any('"type": "reset"' in s for s in ws.sent_str)

        await asr.close()
        assert ws.closed and fake_session.closed

    asyncio.run(_run())


def test_streaming_asr_error_unblocks_finish_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        ws_err = _FakeAsrWs(
            [_FakeWsMsg(aiohttp.WSMsgType.TEXT, json.dumps({"type": "partial", "utterance_id": 1, "text": "半句"}))],
            raise_after=RuntimeError("ws dropped"),
        )
        monkeypatch.setattr(aiohttp, "ClientSession", lambda *a, **kw: _FakeClientSession(ws_err))
        asr = StreamingAsr(VoiceConfig().asr_url, finish_timeout_s=0.2)
        await asr.connect()
        assert await asr.finish() == "半句"
        await asr.close()

        asr2 = StreamingAsr(VoiceConfig().asr_url, finish_timeout_s=0.02)
        asr2._ws = _FakeAsrWs([])  # type: ignore[assignment]
        asr2._last_partial = "超时兜底"
        assert await asr2.finish() == "超时兜底"

        asr2._ws = None
        assert await asr2.finish() == "超时兜底"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# SentenceChunker, clean_for_speech & StreamingLlm tests
# ---------------------------------------------------------------------------

def test_clean_for_speech_and_sentence_chunker_branches() -> None:
    link = "https" + "://example.com/docs"
    raw = f"- **你好** [文档]({link}) {link} （补充）😊\n1. 第二句"
    cleaned = clean_for_speech(raw)
    assert "example.com" not in cleaned
    assert "补充" not in cleaned
    assert "你好" in cleaned and "文档" in cleaned and "第二句" in cleaned

    ch = SentenceChunker(first_min_chars=2, first_max_chars=8, next_soft_chars=12)
    assert ch.feed("") == []
    # Decimal point should NOT break inside 3.14
    assert ch.feed("圆周率3.14") == []
    out = ch.feed("很常用。然后这里有一段超过十二字的分句，再结束。")
    assert out[0] == "圆周率3.14很"
    assert any("再结束。" in c for c in out)
    assert ch.flush() == ""

    # English word-boundary cut on first_max_chars
    en = SentenceChunker(first_min_chars=2, first_max_chars=10, next_soft_chars=20)
    assert en.feed("hello world today") == ["hello"]
    assert en.flush() == "world today"


class _FakeSseResp:
    def __init__(self, lines: list[bytes], status: int = 200) -> None:
        self._lines = lines
        self.status = status
        self.read_called = False

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    @property
    def content(self) -> Any:
        async def _gen() -> Any:
            for line in self._lines:
                yield line
        return _gen()

    async def read(self) -> bytes:
        self.read_called = True
        return b"{}"

    async def __aenter__(self) -> _FakeSseResp:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeLlmSession:
    def __init__(self, responses: list[_FakeSseResp], *, fail_post: bool = False) -> None:
        self._responses = list(responses)
        self._fail_post = fail_post
        self.closed = False
        self.payloads: list[dict[str, Any]] = []

    def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str], **kwargs: Any) -> _FakeSseResp:
        self.payloads.append(json)
        if self._fail_post:
            raise OSError("connection refused")
        return self._responses.pop(0)

    async def close(self) -> None:
        self.closed = True


def test_streaming_llm_tools_fallback_and_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        sse_lines = [
            b"event: ping\n",
            b"data: {bad-json}\n",
            b"data: " + json.dumps({"choices": []}).encode() + b"\n",
            b"data: " + json.dumps({"choices": [{"delta": {"content": "好的"}}]}).encode() + b"\n",
            b"data: " + json.dumps({"choices": [{"delta": {"tool_calls": [
                "ignored-non-dict",
                {"index": 0, "id": "call_time", "function": {"name": "get_current_time", "arguments": {"tz": "local"}}},
                {"index": 1, "function": {"name": "calc", "arguments": "{\"expr\": \"1+1\"}"}},
                {"index": 2, "function": {"name": "bad_args", "arguments": "{not-json}"}},
                {"index": 3, "function": {"name": "  ", "arguments": "{}"}},
            ]}}]}).encode() + b"\n",
            b"data: [DONE]\n",
        ]
        fake_sess = _FakeLlmSession([_FakeSseResp(sse_lines)])
        monkeypatch.setattr(aiohttp, "ClientSession", lambda *a, **kw: fake_sess)

        llm = StreamingLlm(VoiceConfig().ollama_base_url, "qwen2.5:7b")
        chunks = [c async for c in llm.stream_chat_with_tools([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])]
        assert chunks[0] == LlmChunk(kind="text", text="好的")
        tool_chunks = [c for c in chunks if c.kind == "tool_call"]
        assert [(c.tool_id, c.tool_name, c.tool_args) for c in tool_chunks] == [
            ("call_time", "get_current_time", {"tz": "local"}),
            ("call_1", "calc", {"expr": "1+1"}),
            ("call_2", "bad_args", {}),
        ]

        # 400/422 tool-calling unsupported fallback -> retries without tools
        fallback_sess = _FakeLlmSession([
            _FakeSseResp([], status=400),
            _FakeSseResp([
                b"data: " + json.dumps({"choices": [{"delta": {"content": "纯文本回退"}}]}).encode() + b"\n",
                b"data: [DONE]\n",
            ]),
        ])
        llm._session = fallback_sess  # type: ignore[assignment]
        out = [c async for c in llm.stream_chat_with_tools([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])]
        assert [c.text for c in out] == ["纯文本回退"]
        assert "tools" in fallback_sess.payloads[0] and "tools" not in fallback_sess.payloads[1]

        # stream_chat helper
        stream_sess = _FakeLlmSession([
            _FakeSseResp([
                b"data: " + json.dumps({"choices": [{"delta": {"content": "你好"}}]}).encode() + b"\n",
                b"data: [DONE]\n",
            ])
        ])
        llm._session = stream_sess  # type: ignore[assignment]
        assert [t async for t in llm.stream_chat([{"role": "user", "content": "hi"}])] == ["你好"]

        # warmup success + error suppression
        warm_resp = _FakeSseResp([])
        warm_sess = _FakeLlmSession([warm_resp])
        llm._session = warm_sess  # type: ignore[assignment]
        await llm.warmup()
        assert warm_resp.read_called and warm_sess.payloads[0]["max_tokens"] == 1

        llm._session = _FakeLlmSession([], fail_post=True)  # type: ignore[assignment]
        await llm.warmup()  # must not raise
        await llm.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# optimize_config tests
# ---------------------------------------------------------------------------

def _make_hw(tier: str) -> HardwareProfile:
    return HardwareProfile(
        os_name="Darwin", arch="arm64", cpu_cores=12,
        ram_gb=36.0 if tier == "pro" else (16.0 if tier == "standard" else 8.0),
        chip="Apple M3 Pro", gpu_name="Apple M3 Pro", vram_gb=0.0,
        tier=tier,  # type: ignore[arg-type]
        runtimes={"ollama": True, "sherpa_onnx": True},
        recommended_mode="local-onnx",
        recommended_stack={},
    )


def test_optimize_config_all_branches() -> None:
    cfg = VoiceConfig()

    r_onnx = optimize_config("切换本地离线模式", config=cfg, hw=_make_hw("pro"), local_models={"kokoro": True, "x_asr": True})
    assert r_onnx["patch"]["mode"] == "local-onnx"
    r_lite = optimize_config("省内存 offline", config=cfg, hw=_make_hw("lite"), local_models={"kokoro": False, "x_asr": False})
    assert r_lite["patch"]["mode"] == "local-lite"

    assert optimize_config("我要极速低延迟", config=cfg, hw=_make_hw("pro"))["patch"]["silence_ms"] == 220
    assert optimize_config("环境吵，防误打断", config=cfg, hw=_make_hw("pro"))["patch"]["barge_in_frames"] == 4
    assert optimize_config("面试技术架构", config=cfg, hw=_make_hw("pro"))["patch"]["persona"] == "tech"
    assert optimize_config("练英语口语", config=cfg, hw=_make_hw("pro"))["patch"]["persona"] == "english"
    assert optimize_config("轻松闲聊搭子", config=cfg, hw=_make_hw("pro"))["patch"]["persona"] == "companion"

    diag = optimize_config(
        "帮我自动诊断",
        config=cfg,
        hw=_make_hw("pro"),
        telemetry_snapshot={"stats": {"p50_e2e_ms": 1450.0, "barge_in_count": 3, "round_count": 4, "error_count": 2}},
        local_models={"kokoro": True},
        ports={"remote_tts": False},
    )
    assert diag["patch"]["silence_ms"] < cfg.silence_ms
    assert diag["patch"]["barge_in_frames"] > cfg.barge_in_frames
    assert diag["patch"]["mode"] == "local-onnx"

    assert optimize_config("", config=cfg, hw=_make_hw("pro"))["patch"]["silence_ms"] == 280
    assert optimize_config("", config=cfg, hw=_make_hw("standard"))["patch"]["silence_ms"] == 320
    lite_def = optimize_config("", config=cfg, hw=_make_hw("lite"))
    assert lite_def["patch"]["silence_ms"] == 340 and lite_def["patch"]["mode"] == "local-lite"


# ---------------------------------------------------------------------------
# Adaptive short first-clause chunking in local-onnx mode
# ---------------------------------------------------------------------------

class _StubLlm:
    async def stream_chat_with_tools(self, messages: list[dict[str, Any]], *, tools: Any = None) -> Any:
        yield LlmChunk(kind="text", text="现在是中午十二点三十八分。今天天气不错。")

    async def close(self) -> None:
        return None


class _RecordingTts:
    def __init__(self) -> None:
        self.clauses: list[str] = []

    async def synthesize_stream(self, session_id: str, text_stream: Any, **kwargs: Any) -> Any:
        async for clause in text_stream:
            self.clauses.append(clause)
            yield b"\x01\x00" * 160

    async def close(self) -> None:
        return None


class _StubAsr:
    async def send_audio(self, pcm_16k: bytes) -> None:
        return None

    async def finish(self) -> str:
        return ""

    async def reset(self) -> None:
        return None

    async def close(self) -> None:
        return None


def test_multi_token_delta_enforces_first_max_and_onnx_threads() -> None:
    async def _run() -> None:
        events: list[dict[str, Any]] = []
        audio_chunks: list[bytes] = []

        async def send_json(obj: dict[str, Any]) -> None:
            events.append(obj)

        async def send_bytes(data: bytes) -> None:
            audio_chunks.append(data)

        cfg = VoiceConfig(mode="local-onnx", enable_tools=False)
        tts = _RecordingTts()
        sess = VoiceSession(
            cfg, send_json, send_bytes,
            asr=_StubAsr(), llm=_StubLlm(), tts=tts, vad=None,
        )
        sess._mode = "local-onnx"
        await sess.handle_text("现在几点")
        assert sess._active_task is not None
        await asyncio.wait_for(sess._active_task, timeout=2.0)

        assert tts.clauses, "TTS should have received clauses"
        assert len(tts.clauses[0]) <= 14, f"Expected <=14 char first clause, got {tts.clauses[0]!r}"
        assert 2 <= default_onnx_threads() <= 6
        assert LocalKokoroTts(Path(cfg.models_dir) / "kokoro")._num_threads == default_onnx_threads()
        assert "".join(tts.clauses) == "现在是中午十二点三十八分。今天天气不错。"

    asyncio.run(_run())
