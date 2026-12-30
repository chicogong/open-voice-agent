"""Tests for process-wide Kokoro engine cache, LLM warmup dedup, and server startup prewarm."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import make_mocked_request

from open_voice_agent import server as srv
from open_voice_agent.backends import (
    LocalKokoroTts,
    LocalSherpaAsr,
    clear_asr_cache,
    clear_kokoro_cache,
    pick_ollama_model,
    resolve_ollama_model,
)
from open_voice_agent.config import VoiceConfig
from open_voice_agent.llm import StreamingLlm, clear_llm_warmup_cache


def test_kokoro_shares_cached_engine_and_warms_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_kokoro_cache()
    created: list[Any] = []
    generated: list[str] = []

    class _FakeAudio:
        samples = (0.0, 0.1, -0.1)

    class _FakeOfflineTts:
        sample_rate = 24_000

        def __init__(self, cfg: Any) -> None:
            created.append(cfg)

        def generate(self, text: str, *, sid: int = 0, speed: float = 1.0) -> _FakeAudio:
            generated.append(text)
            return _FakeAudio()

    fake_mod = types.SimpleNamespace(
        OfflineTts=_FakeOfflineTts,
        OfflineTtsConfig=lambda **kw: kw,
        OfflineTtsModelConfig=lambda **kw: kw,
        OfflineTtsKokoroModelConfig=lambda **kw: kw,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_mod)

    async def _run() -> None:
        tts1 = LocalKokoroTts(tmp_path, num_threads=4)
        tts2 = LocalKokoroTts(tmp_path, num_threads=4)
        await tts1.warmup()
        await tts2.warmup()

        assert len(created) == 1, "Second LocalKokoroTts instance must reuse cached ONNX engine"
        assert generated == ["你好，我在。"], "Warmup must run only once across sessions"
        assert tts1._engine is tts2._engine
        assert tts1._lock is tts2._lock

    asyncio.run(_run())
    clear_kokoro_cache()


def test_llm_warmup_dedup_and_error_retry() -> None:
    clear_llm_warmup_cache()

    class _Resp:
        def __init__(self, status: int) -> None:
            self.status = status

        async def read(self) -> bytes:
            return b"{}"

        async def __aenter__(self) -> _Resp:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    class _Sess:
        def __init__(self, statuses: list[int]) -> None:
            self.statuses = list(statuses)
            self.calls = 0
            self.closed = False

        def post(self, *args: Any, **kwargs: Any) -> _Resp:
            self.calls += 1
            return _Resp(self.statuses.pop(0))

        async def close(self) -> None:
            self.closed = True

    async def _run() -> None:
        base = VoiceConfig().ollama_base_url
        llm1 = StreamingLlm(base, "qwen3:4b-instruct")
        sess = _Sess([500, 200, 200])
        llm1._session = sess  # type: ignore[assignment]

        # 500 must NOT cache
        await llm1.warmup()
        assert sess.calls == 1

        # 200 caches; second instance skips POST
        await llm1.warmup()
        assert sess.calls == 2

        llm2 = StreamingLlm(base, "qwen3:4b-instruct")
        llm2._session = sess  # type: ignore[assignment]
        await llm2.warmup()
        assert sess.calls == 2

        # force=True bypasses dedup cache
        await llm2.warmup(force=True)
        assert sess.calls == 3

    asyncio.run(_run())
    clear_llm_warmup_cache()


def test_server_on_startup_prewarms_local_stack_and_exposes_health_warmed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []

    class _FakeAsr:
        async def warmup(self) -> None:
            calls.append("asr_warmup")

        async def close(self) -> None:
            calls.append("asr_close")

    class _FakeTts:
        async def warmup(self) -> None:
            calls.append("tts_warmup")

        async def close(self) -> None:
            calls.append("tts_close")

    class _FakeLlm:
        async def warmup(self) -> None:
            calls.append("llm_warmup")

        async def close(self) -> None:
            calls.append("llm_close")

    async def _fake_resolve(_base: str, _pref: str) -> str:
        calls.append("resolve_ollama")
        return "qwen3:4b-instruct"

    monkeypatch.setattr(srv, "_probe_services_sync", lambda _cfg: {"remote_asr": False, "remote_llm": False, "remote_tts": False, "ollama": True})
    monkeypatch.setattr(srv, "inspect_local_models", lambda _d: {"models_dir": str(tmp_path), "silero_vad": True, "x_asr": True, "kokoro": True})
    monkeypatch.setattr(srv, "resolve_ollama_model", _fake_resolve)
    monkeypatch.setattr(srv, "build_asr_backend", lambda _cfg, *, mode, on_partial=None: _FakeAsr())
    monkeypatch.setattr(srv, "build_tts_backend", lambda _cfg, *, mode: _FakeTts())
    monkeypatch.setattr(srv, "build_llm_backend", lambda _cfg, *, mode: _FakeLlm())

    async def _run() -> None:
        cfg = VoiceConfig(mode="local-onnx", models_dir=str(tmp_path), log_dir=str(tmp_path))
        app = srv.create_app(cfg)
        app.freeze()
        await app.startup()
        try:
            await asyncio.sleep(0.05)
            health_handler = next(r.handler for r in app.router.routes() if r.resource and r.resource.canonical == "/health")
            resp = await health_handler(make_mocked_request("GET", "/health"))
            assert resp.status == 200
            data = json.loads(resp.text or "{}")
            assert data["warmed"] is True
            assert data["model"] == "qwen3:4b-instruct"
            assert data["ollama_model"] == "qwen3:4b-instruct"
        finally:
            await app.cleanup()

        assert "asr_warmup" in calls and "tts_warmup" in calls and "llm_warmup" in calls
        assert "asr_close" in calls and "tts_close" in calls and "llm_close" in calls

    asyncio.run(_run())


def test_sherpa_asr_shares_cached_recognizer_with_isolated_streams(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clear_asr_cache()
    created: list[dict[str, Any]] = []
    streams: list[object] = []

    class _FakeRecognizer:
        @classmethod
        def from_transducer(cls, **kw: Any) -> _FakeRecognizer:
            created.append(kw)
            return cls()

        def create_stream(self) -> object:
            s = object()
            streams.append(s)
            return s

    monkeypatch.setitem(sys.modules, "sherpa_onnx", types.SimpleNamespace(OnlineRecognizer=_FakeRecognizer))

    async def _run() -> None:
        a1 = LocalSherpaAsr(tmp_path, num_threads=4)
        a2 = LocalSherpaAsr(tmp_path, num_threads=4)
        await a1.warmup()
        await a2.warmup()

        assert len(created) == 1, "Second LocalSherpaAsr must reuse shared OnlineRecognizer"
        assert a1._rec is a2._rec
        assert a1._stream is not a2._stream, "Each session must own an isolated decode stream"
        assert len(streams) == 2

    asyncio.run(_run())
    clear_asr_cache()


def test_pick_ollama_model_preferences_and_fallback() -> None:
    assert pick_ollama_model("qwen2.5:7b", ["qwen2.5:7b", "qwen3:4b-instruct"]) == "qwen2.5:7b"
    assert pick_ollama_model("qwen3", ["qwen3:latest", "llama3.2:3b"]) == "qwen3:latest"
    assert pick_ollama_model("qwen2.5:7b", ["nomic-embed-text:latest", "qwen3:4b-instruct"]) == "qwen3:4b-instruct"
    assert pick_ollama_model("qwen2.5:7b", ["nomic-embed-text:latest", "mistral:7b"]) == "mistral:7b"
    assert pick_ollama_model("qwen2.5:7b", []) == "qwen2.5:7b"


def test_resolve_ollama_model_parses_tags_and_handles_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import aiohttp

    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, status: int, payload: dict[str, Any]) -> None:
            self.status = status
            self._payload = payload

        async def json(self, *, content_type: Any = None) -> dict[str, Any]:
            del content_type
            return self._payload

        async def __aenter__(self) -> _FakeResp:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    class _FakeSession:
        def __init__(self, **kw: Any) -> None:
            del kw

        def get(self, url: str) -> _FakeResp:
            seen_urls.append(url)
            return _FakeResp(200, {"models": [{"name": "bge-m3-embed:latest"}, {"name": "qwen3:4b-instruct"}]})

        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(aiohttp, "ClientSession", _FakeSession)

    async def _run() -> None:
        base = VoiceConfig().ollama_base_url
        picked = await resolve_ollama_model(base, "qwen2.5:7b")
        assert picked == "qwen3:4b-instruct"
        assert seen_urls and seen_urls[0].endswith("/api/tags") and "/v1/api/tags" not in seen_urls[0]

    asyncio.run(_run())

    class _FailSession:
        def __init__(self, **kw: Any) -> None:
            del kw

        def get(self, url: str) -> Any:
            del url
            raise OSError("offline")

        async def __aenter__(self) -> _FailSession:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(aiohttp, "ClientSession", _FailSession)
    assert asyncio.run(resolve_ollama_model(VoiceConfig().ollama_base_url, "qwen2.5:7b")) == "qwen2.5:7b"
