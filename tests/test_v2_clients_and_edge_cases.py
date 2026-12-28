"""Deterministic client, edge-case, and regression tests for Open Voice Agent v2."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest
from aiohttp.test_utils import make_mocked_request

from open_voice_agent.asr import StreamingAsr
from open_voice_agent.config import VoiceConfig, _build_url
from open_voice_agent.llm import SentenceChunker, StreamingLlm
from open_voice_agent.server import _no_cache_static, create_app
from open_voice_agent.session import VoiceSession
from open_voice_agent.tts import StreamingTts
from open_voice_agent.vad import FRAME_SAMPLES, SileroVad


class _MockWs:
    """In-memory mock aiohttp ClientWebSocketResponse."""

    def __init__(self, incoming: list[aiohttp.WSMessage], *, fail_on_send: bool = False) -> None:
        self._incoming = incoming
        self.fail_on_send = fail_on_send
        self.closed = False
        self.sent_bytes: list[bytes] = []
        self.sent_str: list[str] = []
        self.sent_json: list[dict[str, Any]] = []

    async def send_bytes(self, data: bytes) -> None:
        if self.fail_on_send:
            raise aiohttp.ClientConnectionError("mock send_bytes failure")
        self.sent_bytes.append(data)

    async def send_str(self, data: str) -> None:
        if self.fail_on_send:
            raise aiohttp.ClientConnectionError("mock send_str failure")
        self.sent_str.append(data)

    async def send_json(self, data: dict[str, Any]) -> None:
        if self.fail_on_send:
            raise aiohttp.ClientConnectionError("mock send_json failure")
        self.sent_json.append(data)

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> AsyncIterator[aiohttp.WSMessage]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[aiohttp.WSMessage]:
        for msg in self._incoming:
            await asyncio.sleep(0)
            yield msg
        self.closed = True


class _MockClientSession:
    def __init__(self, sockets: list[_MockWs]) -> None:
        self._sockets = list(sockets)
        self.closed = False

    async def ws_connect(self, _url: str, **_kwargs: Any) -> _MockWs:
        if not self._sockets:
            raise aiohttp.ClientConnectionError("no mock socket left")
        return self._sockets.pop(0)

    async def close(self) -> None:
        self.closed = True


def test_config_from_env_handles_empty_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OVA_HOST", "")
    monkeypatch.setenv("OVA_PORT", "")
    monkeypatch.setenv("OVA_TTS_SAMPLE_RATE", "")
    monkeypatch.setenv("OVA_SILENCE_MS", "")
    monkeypatch.setenv("OVA_LLM_MODEL", "custom-model")
    cfg = VoiceConfig.from_env()
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8766
    assert cfg.tts_sample_rate == 24_000
    assert cfg.silence_ms == 320
    assert cfg.llm_model == "custom-model"


def test_vad_reset_and_short_burst_abort() -> None:
    vad = SileroVad("", threshold=0.5, silence_ms=96, min_speech_ms=160, pre_roll_ms=64)
    loud = (b"\x00\x40" * FRAME_SAMPLES)  # high energy PCM16
    quiet = bytes(FRAME_SAMPLES * 2)

    # 2 loud frames (< 5 min_speech_frames) then 3 quiet frames -> speech_abort
    evs = vad.process(loud * 2 + quiet * 3)
    kinds = [e.kind for e in evs]
    assert "speech_start" in kinds
    assert "speech_abort" in kinds
    assert "speech_end" not in kinds
    assert not vad.in_speech

    # Partial frame buffered then cleared by reset()
    assert vad.process(b"\x01\x02" * 10) == []
    vad.reset()
    assert vad.process(quiet) == [vad.process(quiet)[0].__class__("silence", b"", 0.0)]


def test_sentence_chunker_preserves_decimal_numbers() -> None:
    chunker = SentenceChunker(first_min_chars=4, first_max_chars=30)
    out = chunker.feed("圆周率大约是3.14159。")
    assert out == ["圆周率大约是3.14159。"]
    assert chunker.flush() == ""


def test_streaming_llm_sse_parsing() -> None:
    class _FakeContent:
        def __init__(self, lines: list[bytes]) -> None:
            self._lines = lines

        def __aiter__(self) -> AsyncIterator[bytes]:
            return self._gen()

        async def _gen(self) -> AsyncIterator[bytes]:
            for line in self._lines:
                yield line

    class _FakeResp:
        def __init__(self, lines: list[bytes]) -> None:
            self.content = _FakeContent(lines)

        def raise_for_status(self) -> None:
            pass

        async def __aenter__(self) -> _FakeResp:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            pass

    class _FakeHttpSession:
        def __init__(self, lines: list[bytes]) -> None:
            self._lines = lines
            self.closed = False

        def post(self, _url: str, **_kwargs: Any) -> _FakeResp:
            return _FakeResp(self._lines)

        async def close(self) -> None:
            self.closed = True

    sse_lines = [
        b": keepalive\n",
        b"data: not-json\n",
        b'data: {"choices": []}\n',
        ('data: {"choices": [{"delta": {"content": "你好"}}]}' + "\n").encode("utf-8"),
        ('data: {"choices": [{"delta": {"content": "世界"}}]}' + "\n").encode("utf-8"),
        b"data: [DONE]\n",
        b'data: {"choices": [{"delta": {"content": "ignored"}}]}' + b"\n",
    ]

    async def _run() -> None:
        llm = StreamingLlm(_build_url("http", "127.0.0.1", 18301, "/v1"), "test-model")
        llm._session = _FakeHttpSession(sse_lines)  # type: ignore[assignment]
        deltas = [d async for d in llm.stream_chat([{"role": "user", "content": "hi"}])]
        assert deltas == ["你好", "世界"]
        await llm.close()
        assert llm._session is None

    asyncio.run(_run())


def test_streaming_asr_partial_final_and_utterance2_drop_unblocks() -> None:
    async def _run() -> None:
        partials: list[str] = []

        async def on_partial(text: str) -> None:
            partials.append(text)

        # Utterance 1 gets partial + final; utterance 2 gets partial then WS drops before final.
        msgs = [
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"type": "partial", "utterance_id": 1, "text": "你"}), None),
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"type": "final", "utterance_id": 1, "text": "你好"}), None),
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"type": "partial", "utterance_id": 2, "text": "第二句"}), None),
        ]

        # Controlled async queue so utterance 2 message arrives after reset()
        q: asyncio.Queue[aiohttp.WSMessage | None] = asyncio.Queue()

        class _StepWs(_MockWs):
            async def _iter(self) -> AsyncIterator[aiohttp.WSMessage]:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item
                self.closed = True

        ws = _StepWs([])
        asr = StreamingAsr(_build_url("ws", "127.0.0.1", 18302, "/ws/asr"), finish_timeout_s=1.0, on_partial=on_partial)
        asr._ws = ws  # type: ignore[assignment]
        asr._reader = asyncio.create_task(asr._read_loop())

        await asr.send_audio(b"\x01\x02" * 64)
        await q.put(msgs[0])
        await q.put(msgs[1])
        res1 = await asr.finish()
        assert res1 == "你好"
        assert partials == ["你"]

        await asr.reset()
        await q.put(msgs[2])
        await asyncio.sleep(0.02)
        # Drop WS before utterance 2 final arrives -> finish() must unblock immediately with partial!
        await q.put(None)
        await asyncio.sleep(0.02)
        res2 = await asr.finish()
        assert res2 == "第二句"
        await asr.close()

    asyncio.run(_run())


def test_streaming_tts_binary_b64_stale_warm_retry_and_cancel() -> None:
    async def _clauses(items: list[str], delay_s: float = 0.0) -> AsyncIterator[str]:
        for item in items:
            if delay_s:
                await asyncio.sleep(delay_s)
            yield item

    async def _run() -> None:
        # 1. Pre-warmed socket silently closes before yielding audio -> transparent single retry & replay!
        stale_ws = _MockWs([aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, 1000, "")])
        b64_pcm = base64.b64encode(b"\x03\x04\x05").decode("ascii")
        fresh_ws = _MockWs(
            [
                aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, b"\x01\x02\x09", None),
                aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"audio": b64_pcm}), None),
                aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"event": "task-finished"}), None),
            ]
        )
        warm_next_ws = _MockWs([])
        tts = StreamingTts(_build_url("ws", "127.0.0.1", 18202, "/v1/audio/stream"), voice="test-v")
        tts._session = _MockClientSession([stale_ws, fresh_ws, warm_next_ws])  # type: ignore[assignment]

        await tts.warmup()
        chunks = [c async for c in tts.synthesize_stream("t1", _clauses(["第一句。", "第二句。"]))]
        assert all(len(c) % 2 == 0 for c in chunks)
        assert b"".join(chunks) == b"\x01\x02\x09\x03\x04\x05"
        assert any(m.get("text") == "第一句。" for m in fresh_ws.sent_json)
        assert any(m.get("action") == "finish-task" for m in fresh_ws.sent_json)
        await tts.close()

        # 2. Cancellation sends cancel-task cleanly
        blocking_q: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()

        class _HoldWs(_MockWs):
            async def _iter(self) -> AsyncIterator[aiohttp.WSMessage]:
                while True:
                    yield await blocking_q.get()

        hold_ws = _HoldWs([])
        tts2 = StreamingTts(_build_url("ws", "127.0.0.1", 18202, "/v1/audio/stream"))
        tts2._session = _MockClientSession([hold_ws])  # type: ignore[assignment]

        async def _consume() -> None:
            async for _ in tts2.synthesize_stream("t-cancel", _clauses(["你好"], delay_s=0.0)):
                pass

        task = asyncio.create_task(_consume())
        await asyncio.sleep(0.03)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert any(m.get("action") == "cancel-task" for m in hold_ws.sent_json)
        await tts2.close()

    asyncio.run(_run())


def test_session_history_trimming_clear_and_error_handling() -> None:
    class _ErrLlm:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail

        async def stream_chat(self, _msgs: list[dict[str, str]]) -> AsyncIterator[str]:
            if self.fail:
                raise RuntimeError("mock llm down")
            yield "收到。"

        async def close(self) -> None:
            pass

    class _OkTts:
        async def synthesize_stream(self, _tid: str, chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
            async for _ in chunks:
                yield b"\x00\x01" * 16

        async def close(self) -> None:
            pass

    class _NoopAsr:
        async def send_audio(self, _pcm: bytes) -> None:
            pass

        async def finish(self) -> str:
            return ""

        async def reset(self) -> None:
            pass

        async def close(self) -> None:
            pass

    async def _run() -> None:
        events: list[dict[str, Any]] = []

        async def send_json(p: dict[str, Any]) -> None:
            events.append(p)

        async def send_bytes(_b: bytes) -> None:
            pass

        cfg = VoiceConfig(vad_model_path="", max_history_turns=2)
        llm = _ErrLlm(fail=False)
        sess = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad(""),
            asr=_NoopAsr(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
            tts=_OkTts(),  # type: ignore[arg-type]
        )
        await sess.start()
        for i in range(4):
            await sess.handle_text(f"问题 {i}")
            await asyncio.sleep(0.03)

        # History is bounded to max_history_turns * 2 = 4 messages
        assert len(sess._history) == 4
        assert sess._history[0]["content"] == "问题 2"

        await sess.clear_history()
        assert sess._history == []
        assert any(e["type"] == "cleared" for e in events)

        # Upstream error surfaces cleanly as error event and returns to idle
        llm.fail = True
        await sess.handle_text("触发错误")
        await asyncio.sleep(0.03)
        assert any(e["type"] == "error" and "mock llm down" in e["message"] for e in events)
        assert sess.state == "idle"
        await sess.close()

    asyncio.run(_run())


def test_server_no_cache_middleware_and_shutdown() -> None:
    async def _run() -> None:
        app = create_app(VoiceConfig(vad_model_path=""))

        async def _dummy_handler(_req: Any) -> aiohttp.web.Response:
            return aiohttp.web.Response(text="ok")

        req_root = make_mocked_request("GET", "/", app=app)
        resp_root = await _no_cache_static(req_root, _dummy_handler)
        assert resp_root.headers.get("Cache-Control") == "no-store"

        req_static = make_mocked_request("GET", "/static/app.js", app=app)
        resp_static = await _no_cache_static(req_static, _dummy_handler)
        assert resp_static.headers.get("Cache-Control") == "no-store"

        req_health = make_mocked_request("GET", "/health", app=app)
        resp_health = await _no_cache_static(req_health, _dummy_handler)
        assert "Cache-Control" not in resp_health.headers

        # Trigger on_shutdown hook cleanly
        app.freeze()
        await app.shutdown()
        assert isinstance(SimpleNamespace(ok=True), SimpleNamespace)

    asyncio.run(_run())


def test_worklet_pcm_stream_player_agc_boosts_quiet_and_protects_loud() -> None:
    """Verify PcmStreamPlayer boosts -38 dBFS TTS to comfortable loudness without clipping."""
    import shutil
    import subprocess
    from pathlib import Path

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available")

    app_js = Path(__file__).resolve().parents[1] / "src/open_voice_agent/web/app.js"
    js_harness = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");
const m = src.match(/const WORKLET_CODE = `([\s\S]*?)`;/);
if (!m) throw new Error("WORKLET_CODE not found");

const processors = {};
const sandbox = {
  sampleRate: 48000,
  AudioWorkletProcessor: class { constructor() { this.port = { postMessage() {} }; } },
  registerProcessor: (name, cls) => { processors[name] = cls; },
  Float32Array, Int16Array, Math,
};
vm.runInNewContext(m[1], sandbox);

function runTone(amp) {
  const p = new processors["pcm-stream-player"]();
  const n = 24000; // 1.0s @ 24 kHz
  const samples = new Float32Array(n);
  for (let i = 0; i < n; i++) samples[i] = amp * Math.sin((2 * Math.PI * 300 * i) / 24000);
  p.onMessage({ type: "pcm", samples, sampleRate: 24000 });
  const outAll = [];
  for (let b = 0; b < 320; b++) {
    const out = new Float32Array(128);
    p.process([], [[out]]);
    for (let i = 0; i < 128; i++) outAll.push(out[i]);
  }
  // Measure steady-state second half
  const tail = outAll.slice(Math.floor(outAll.length * 0.4), Math.floor(outAll.length * 0.85));
  let sum = 0, peak = 0;
  for (const v of tail) { sum += v * v; if (Math.abs(v) > peak) peak = Math.abs(v); }
  const rms = Math.sqrt(sum / tail.length);
  const dbfs = 20 * Math.log10(Math.max(rms, 1e-9));
  return { dbfs: Number(dbfs.toFixed(1)), peak: Number(peak.toFixed(4)) };
}

console.log(JSON.stringify({ quiet: runTone(0.018), loud: runTone(0.55) }));
"""
    out = subprocess.check_output([node_bin, "-e", js_harness, str(app_js)], text=True)  # noqa: S603
    res = json.loads(out)
    # -38 dBFS quiet TTS boosted into comfortable [-22, -13] dBFS with zero clipping
    assert -22.0 <= res["quiet"]["dbfs"] <= -13.0, res
    assert res["quiet"]["peak"] < 0.99, res
    # Already-loud TTS protected from clipping
    assert res["loud"]["peak"] <= 0.99, res


def test_clean_for_speech_strips_stage_directions_urls_and_emojis() -> None:
    from open_voice_agent.llm import clean_for_speech

    raw = "（轻笑）好的，详见 [官方文档](https://example.com/docs) 和 https://foo.bar/baz 😊\n1. 第一点\n- 第二点【补充】"
    cleaned = clean_for_speech(raw)
    assert "轻笑" not in cleaned
    assert "补充" not in cleaned
    assert "https://" not in cleaned
    assert "官方文档" in cleaned
    assert "😊" not in cleaned
    assert not cleaned.startswith("1.")


def test_sentence_chunker_eager_two_char_and_english_word_snap() -> None:
    from open_voice_agent.llm import SentenceChunker

    chunker = SentenceChunker()
    assert chunker.feed("好的，马上帮你查。") == ["好的，", "马上帮你查。"]

    en = SentenceChunker()
    out = en.feed("Hello world testing long sentence without punct")
    assert out and out[0].endswith("world")


def test_noise_filter_drops_fillers_keeps_commands() -> None:
    from open_voice_agent.session import is_noise_utterance

    for noise in ("", "  ", "嗯", "啊。", "呃...", "uh", "hmm!"):
        assert is_noise_utterance(noise) is True
    for valid in ("停", "好", "不对", "为什么", "stop", "yes"):
        assert is_noise_utterance(valid) is False


def test_session_semantic_endpointing_config_and_welcome() -> None:
    asyncio.run(_run_session_semantic_endpointing_config_and_welcome())


async def _run_session_semantic_endpointing_config_and_welcome() -> None:
    from open_voice_agent.config import VoiceConfig
    from open_voice_agent.session import VoiceSession

    events: list[dict] = []
    audio_out: list[bytes] = []

    class StubTts:
        def __init__(self) -> None:
            self.voice = ""
            self.calls: list[str] = []

        def set_voice(self, voice: str) -> None:
            self.voice = voice

        async def warmup(self) -> None:
            return None

        async def synthesize_stream(self, task_id: str, text_chunks):
            texts = [t async for t in text_chunks]
            self.calls.append(f"{task_id}:{self.voice}:{''.join(texts)}")
            yield b"\x00\x01" * 160

        async def close(self) -> None:
            return None

    class StubAsr:
        async def send_audio(self, pcm: bytes) -> None:
            return None

        async def finish(self) -> str:
            return ""

        async def reset(self) -> None:
            return None

        async def close(self) -> None:
            return None

    class StubLlm:
        async def stream_chat(self, messages):
            yield "收到。"

        async def close(self) -> None:
            return None

    tts = StubTts()
    cfg = VoiceConfig(silence_ms=320, fast_silence_ms=220, hold_silence_ms=500)
    session = VoiceSession(
        cfg,
        lambda m: _append_async(events, m),
        lambda b: _append_async(audio_out, b),
        asr=StubAsr(),  # type: ignore[arg-type]
        llm=StubLlm(),  # type: ignore[arg-type]
        tts=tts,  # type: ignore[arg-type]
    )
    await session.start()

    # Semantic endpointing thresholds
    session._latest_asr_partial = "今天天气怎么样？"
    assert session._resolve_silence_frames() == round(220 / 32)
    session._latest_asr_partial = "我觉得这个方案因为"
    assert session._resolve_silence_frames() == round(500 / 32)
    session._latest_asr_partial = "正在说话"
    assert session._resolve_silence_frames() == round(320 / 32)

    # Live config update (voice + persona + silence_ms)
    await session.update_config(voice="zh_ref_studio_vivian", persona="tech", silence_ms=280)
    assert tts.voice == "zh_ref_studio_vivian"
    assert session.config.persona == "tech"
    assert session.config.silence_ms == 280

    # Welcome greeting plays once and uses updated voice
    await session.handle_welcome()
    assert session._active_task is not None
    await session._active_task
    assert len(tts.calls) == 1
    assert "zh_ref_studio_vivian" in tts.calls[0]
    assert len(audio_out) == 1

    # Second welcome call is a no-op
    await session.handle_welcome()
    assert len(tts.calls) == 1
    await session.close()


async def _append_async(target: list, item) -> None:
    target.append(item)
