"""Unit tests for WebSocketStreamingAsrProvider (dual-protocol) and OpenAICompatibleLlm pooling."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import pytest

from open_voice_agent.asr import (
    StreamingAsrConfig,
    WebSocketStreamingAsrProvider,
)
from open_voice_agent.cli_parser import build_parser
from open_voice_agent.llm.openai_compat import OpenAICompatibleLlm
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent_text: list[dict[str, Any]] = []
        self.sent_bytes: list[bytes] = []
        self.incoming: asyncio.Queue[tuple[Literal["text", "binary", "close"], str | bytes]] = asyncio.Queue()
        self.closed = False

    async def send_text(self, payload: str) -> None:
        self.sent_text.append(json.loads(payload))

    async def send_bytes(self, payload: bytes) -> None:
        self.sent_bytes.append(payload)

    async def receive(self) -> tuple[Literal["text", "binary", "close"], str | bytes]:
        return await self.incoming.get()

    async def close(self) -> None:
        self.closed = True
        await self.incoming.put(("close", b""))

    def push_json(self, obj: dict[str, Any]) -> None:
        self.incoming.put_nowait(("text", json.dumps(obj)))


def _dummy_frame(seq: int = 0) -> PcmFrame:
    return PcmFrame(sequence=seq, data=b"\x01\x00" * (PCM_FRAME_BYTES // 2))


def test_openai_realtime_asr_protocol_delta_and_commit() -> None:
    async def _run() -> None:
        ws = _FakeWebSocket()
        seen_headers: dict[str, str] = {}

        async def connector(url: str, headers: dict[str, str], timeout_s: float) -> _FakeWebSocket:
            seen_headers.update(headers)
            return ws

        provider = WebSocketStreamingAsrProvider(
            StreamingAsrConfig(
                url="ws" + "://127.0.0.1:18302/v1/realtime?intent=transcription",
                protocol="openai-realtime",
                model="paraformer-zh-en",
                language="zh",
                api_key="sk-test",
            ),
            connector=connector,
        )
        stream = await provider.open_stream()
        try:
            assert seen_headers["OpenAI-Beta"] == "realtime=v1"
            assert seen_headers["Authorization"] == "Bearer sk-test"
            assert ws.sent_text[0]["type"] == "transcription_session.update"
            assert ws.sent_text[0]["session"]["input_audio_transcription"]["model"] == "paraformer-zh-en"

            ws.push_json({"type": "conversation.item.input_audio_transcription.delta", "delta": "你好"})
            upd1 = await stream.send_audio(_dummy_frame(0))
            assert upd1 is not None
            assert upd1.text == "你好"
            assert upd1.is_final is False
            assert ws.sent_text[1]["type"] == "input_audio_buffer.append"
            assert base64.b64decode(ws.sent_text[1]["audio"]) == _dummy_frame(0).data

            ws.push_json({"type": "conversation.item.input_audio_transcription.delta", "delta": "世界"})
            upd2 = await stream.send_audio(_dummy_frame(1))
            assert upd2 is not None
            assert upd2.text == "你好世界"
            assert upd2.is_final is False

            ws.push_json({"type": "conversation.item.input_audio_transcription.completed", "transcript": "你好世界！"})
            final = await stream.finish()
            assert final is not None
            assert final.text == "你好世界！"
            assert final.is_final is True
            assert ws.sent_text[-1]["type"] == "input_audio_buffer.commit"

            await stream.reset()
            assert ws.sent_text[-1]["type"] == "input_audio_buffer.clear"
        finally:
            await stream.aclose()
            assert ws.closed

    asyncio.run(_run())


def test_json_pcm_asr_protocol_binary_and_utterance_id() -> None:
    async def _run() -> None:
        ws = _FakeWebSocket()

        async def connector(url: str, headers: dict[str, str], timeout_s: float) -> _FakeWebSocket:
            return ws

        provider = WebSocketStreamingAsrProvider(
            StreamingAsrConfig(
                url="ws" + "://127.0.0.1:18302/ws/asr",
                protocol="json-pcm",
            ),
            connector=connector,
        )
        stream = await provider.open_stream()
        try:
            # Stale utterance_id=99 must be ignored
            ws.push_json({"type": "partial", "text": "旧句子", "utterance_id": 99})
            ws.push_json({"type": "partial", "text": "测试", "utterance_id": 1})
            upd = await stream.send_audio(_dummy_frame(0))
            assert upd is not None
            assert upd.text == "测试"
            assert upd.is_final is False
            assert len(ws.sent_bytes) == 1

            ws.push_json({"type": "final", "text": "测试通过", "utterance_id": 1})
            final = await stream.finish()
            assert final is not None
            assert final.text == "测试通过"
            assert final.is_final is True
            assert ws.sent_text[-1] == {"type": "end", "utterance_id": 1}

            await stream.reset()
            assert ws.sent_text[-1] == {"type": "reset", "utterance_id": 2}
        finally:
            await stream.aclose()

    asyncio.run(_run())


def test_browser_config_and_cli_streaming_asr_validation() -> None:
    with pytest.raises(ValueError, match="--asr-url"):
        BrowserServerConfig(enable_asr=True, asr_provider="streaming")

    cfg = BrowserServerConfig(
        enable_asr=True,
        asr_provider="streaming",
        asr_url="ws" + "://127.0.0.1:18302/v1/realtime?intent=transcription",
        asr_protocol="openai-realtime",
    )
    assert cfg.asr_protocol == "openai-realtime"

    parsed = build_parser().parse_args(
        [
            "browser",
            "--asr",
            "--asr-provider",
            "streaming",
            "--asr-url",
            "ws" + "://127.0.0.1:18302/ws/asr",
            "--asr-protocol",
            "json-pcm",
        ]
    )
    assert parsed.asr is True
    assert parsed.asr_provider == "streaming"
    assert parsed.asr_protocol == "json-pcm"


class _FakeHttpxResponse:
    def __init__(self, lines: list[str], status_code: int = 200) -> None:
        self._lines = lines
        self.status_code = status_code

    async def aiter_lines(self) -> AsyncIterator[str]:
        for line in self._lines:
            yield line

    async def aread(self) -> bytes:
        return b""


class _FakeHttpxClient:
    def __init__(self) -> None:
        self.get_urls: list[str] = []
        self.post_count = 0
        self.is_closed = False

    async def get(self, url: str, headers: dict[str, str] | None = None, timeout: float | None = None) -> Any:
        self.get_urls.append(url)
        return _FakeHttpxResponse([])

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[_FakeHttpxResponse]:
        self.post_count += 1
        lines = [
            'data: {"choices":[{"delta":{"content":"你好"}}]}',
            "data: [DONE]",
        ]
        yield _FakeHttpxResponse(lines)

    async def aclose(self) -> None:
        self.is_closed = True


def test_openai_compatible_llm_reuses_httpx_pool_and_warms_up() -> None:
    async def _run() -> None:
        fake_client = _FakeHttpxClient()
        llm = OpenAICompatibleLlm(
            model="Qwen/Qwen3-4B-Instruct-2507",
            base_url="http" + "://127.0.0.1:18301/v1",
            http_client=fake_client,
        )
        await llm.warmup()
        assert fake_client.get_urls == ["http" + "://127.0.0.1:18301/v1/models"]

        turn1 = "".join([c async for c in llm.stream("第一句")])
        turn2 = "".join([c async for c in llm.stream("第二句")])
        assert turn1 == "你好"
        assert turn2 == "你好"
        assert fake_client.post_count == 2
        # Injected external client is not owned, so aclose keeps it open
        await llm.aclose()
        assert fake_client.is_closed is False

    asyncio.run(_run())


def test_streaming_asr_config_validation_and_session_update() -> None:
    from open_voice_agent.asr.websocket import build_openai_session_update

    with pytest.raises(ValueError, match="ws:// or wss://"):
        StreamingAsrConfig(url="http" + "://127.0.0.1:18302/ws/asr")
    with pytest.raises(ValueError, match="unsupported streaming ASR protocol"):
        StreamingAsrConfig(url="ws" + "://127.0.0.1:18302/ws/asr", protocol="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sample_rate"):
        StreamingAsrConfig(url="ws" + "://127.0.0.1:18302/ws/asr", sample_rate=0)
    with pytest.raises(ValueError, match="timeouts"):
        StreamingAsrConfig(url="ws" + "://127.0.0.1:18302/ws/asr", connect_timeout_s=0)
    with pytest.raises(ValueError, match="timeouts"):
        StreamingAsrConfig(url="ws" + "://127.0.0.1:18302/ws/asr", finish_timeout_s=-1)

    minimal = build_openai_session_update(StreamingAsrConfig(url="wss" + "://example.com/v1/realtime"))
    assert "input_audio_transcription" not in minimal["session"]
    with_lang = build_openai_session_update(StreamingAsrConfig(url="wss" + "://example.com/v1/realtime", language="en"))
    assert with_lang["session"]["input_audio_transcription"] == {"language": "en"}


def test_parse_ws_asr_event_edge_cases() -> None:
    from open_voice_agent.asr.websocket import parse_ws_asr_event

    assert parse_ws_asr_event("openai-realtime", {"type": 123}) == (None, False, None)
    assert parse_ws_asr_event("openai-realtime", {"type": "error", "error": {"message": "boom"}}) == (
        None,
        False,
        "boom",
    )
    assert parse_ws_asr_event("openai-realtime", {"type": "error", "message": "oops"}) == (
        None,
        False,
        "oops",
    )
    assert parse_ws_asr_event("openai-realtime", {"type": "error"}) == (
        None,
        False,
        "streaming ASR error",
    )
    assert parse_ws_asr_event(
        "openai-realtime",
        {"type": "conversation.item.input_audio_transcription.delta", "delta": ""},
    ) == (None, False, None)
    assert parse_ws_asr_event(
        "openai-realtime",
        {"type": "conversation.item.input_audio_transcription.failed", "error": {"message": "asr fail"}},
    ) == (None, False, "asr fail")
    assert parse_ws_asr_event(
        "openai-realtime",
        {"type": "conversation.item.input_audio_transcription.failed"},
    ) == (None, False, "transcription failed")
    assert parse_ws_asr_event("openai-realtime", {"type": "session.created"}) == (None, False, None)
    assert parse_ws_asr_event("json-pcm", {"type": "partial", "text": "   "}) == (None, False, None)
    assert parse_ws_asr_event("json-pcm", {"type": "unknown"}) == (None, False, None)


def test_ws_asr_stream_errors_timeout_and_noise_frames() -> None:
    async def _run() -> None:
        ws = _FakeWebSocket()

        async def connector(url: str, headers: dict[str, str], timeout_s: float) -> _FakeWebSocket:
            return ws

        provider = WebSocketStreamingAsrProvider(
            StreamingAsrConfig(
                url="ws" + "://127.0.0.1:18302/ws/asr",
                protocol="json-pcm",
                finish_timeout_s=0.05,
                extra_headers=(("X-Test", "1"),),
            ),
            connector=connector,
        )
        assert provider._build_headers()["X-Test"] == "1"
        stream = await provider.open_stream()
        try:
            # Noise frames (binary, malformed JSON, non-dict JSON, unknown type) are ignored.
            ws.incoming.put_nowait(("binary", b"\x00\x01"))
            ws.incoming.put_nowait(("text", "{bad-json"))
            ws.incoming.put_nowait(("text", "[1, 2, 3]"))
            ws.push_json({"type": "noop"})
            ws.push_json({"type": "partial", "text": "兜底文本", "utterance_id": 1})
            upd = await stream.send_audio(_dummy_frame(0))
            assert upd is not None and upd.text == "兜底文本"

            # Finish times out cleanly and falls back to last partial text.
            final = await stream.finish()
            assert final is not None and final.text == "兜底文本" and final.is_final is True
            # Second finish returns None; sending audio after finish raises.
            assert await stream.finish() is None
            with pytest.raises(RuntimeError, match="after finish"):
                await stream.send_audio(_dummy_frame(1))
        finally:
            await stream.aclose()
            # Double aclose & reset after close are safe no-ops.
            await stream.aclose()
            await stream.reset()
            await provider.aclose()

        # Server error event surfaces cleanly on finish().
        ws2 = _FakeWebSocket()

        async def connector2(url: str, headers: dict[str, str], timeout_s: float) -> _FakeWebSocket:
            return ws2

        provider2 = WebSocketStreamingAsrProvider(
            StreamingAsrConfig(url="ws" + "://127.0.0.1:18302/ws/asr", protocol="json-pcm"),
            connector=connector2,
        )
        stream2 = await provider2.open_stream()
        try:
            ws2.push_json({"type": "error", "error": {"message": "upstream down"}})
            await asyncio.sleep(0.01)
            with pytest.raises(RuntimeError, match="upstream down"):
                await stream2.finish()
        finally:
            await stream2.aclose()

        # Reader exception propagates cleanly.
        class _BoomWebSocket(_FakeWebSocket):
            async def receive(self) -> tuple[Literal["text", "binary", "close"], str | bytes]:
                raise ConnectionError("socket reset")

        ws3 = _BoomWebSocket()

        async def connector3(url: str, headers: dict[str, str], timeout_s: float) -> _FakeWebSocket:
            return ws3

        provider3 = WebSocketStreamingAsrProvider(
            StreamingAsrConfig(url="ws" + "://127.0.0.1:18302/ws/asr", protocol="json-pcm"),
            connector=connector3,
        )
        stream3 = await provider3.open_stream()
        try:
            await asyncio.sleep(0.01)
            with pytest.raises(RuntimeError, match="socket reset"):
                await stream3.finish()
        finally:
            await stream3.aclose()

        # Remote close returns last text cleanly.
        ws4 = _FakeWebSocket()

        async def connector4(url: str, headers: dict[str, str], timeout_s: float) -> _FakeWebSocket:
            return ws4

        provider4 = WebSocketStreamingAsrProvider(
            StreamingAsrConfig(url="ws" + "://127.0.0.1:18302/ws/asr", protocol="json-pcm"),
            connector=connector4,
        )
        stream4 = await provider4.open_stream()
        try:
            ws4.incoming.put_nowait(("close", b""))
            closed_final = await stream4.finish()
            assert closed_final is not None and closed_final.text == "" and closed_final.is_final is True
        finally:
            await stream4.aclose()

    asyncio.run(_run())


def test_desktop_requires_explicit_final_instead_of_executing_partial() -> None:
    from open_voice_agent.asr.websocket import WebSocketStreamingAsrStream

    async def run() -> None:
        for ending in ("close", "timeout", "empty"):
            ws = _FakeWebSocket()
            stream = WebSocketStreamingAsrStream(
                StreamingAsrConfig(
                    url="ws://localhost/ws/asr", protocol="json-pcm", finish_timeout_s=0.02, require_final=True
                ),
                ws,
            )
            await ws.incoming.put(("text", json.dumps({"type": "partial", "text": "打开计算器"})))
            if ending == "close":
                await ws.close()
            if ending == "empty":
                await ws.incoming.put(("text", json.dumps({"type": "final", "text": ""})))
                result = await stream.finish()
                assert result is not None and not result.text
            else:
                with pytest.raises(RuntimeError, match="confirmed"):
                    await stream.finish()
            await stream.aclose()

    asyncio.run(run())


def test_reset_barrier_ignores_late_asr_final() -> None:
    from open_voice_agent.asr.websocket import WebSocketStreamingAsrStream

    async def run() -> None:
        ws = _FakeWebSocket()
        config = StreamingAsrConfig(
            url="ws://localhost/ws/asr",
            protocol="json-pcm",
            require_final=True,
            require_reset_ack=True,
            finish_timeout_s=0.2,
        )
        stream = WebSocketStreamingAsrStream(config, ws)
        reset = asyncio.create_task(stream.reset())
        await asyncio.sleep(0)
        assert not reset.done()
        for kind, text in [("final", "old"), ("reset_ok", ""), ("final", "new")]:
            await ws.incoming.put(("text", json.dumps({"type": kind, "text": text})))
        await reset
        result = await stream.finish()
        assert result is not None and result.text == "new"
        await stream.aclose()

    asyncio.run(run())
