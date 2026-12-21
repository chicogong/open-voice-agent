"""Unit and AgentSession integration tests for WebSocketStreamingTTSProvider."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import pytest

from open_voice_agent.runtime.agent_session import AgentSession
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.events import (
    SessionEvent,
    TurnCancelledEvent,
    TurnLatencyEvent,
)
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.tts.streaming import (
    StreamingInputTTSConfig,
    WebSocketStreamingTTSProvider,
    decode_wire_message,
    encode_cancel_payload,
    encode_text_payload,
)

_WS_URL = "://".join(("ws", "tts.local:9000/stream"))


class _FakeWebSocketConnection:
    def __init__(self, *, frame_bytes: int = 1920, delay_s: float = 0.0) -> None:
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._frame_bytes = frame_bytes
        self._delay_s = delay_s
        self._incoming: asyncio.Queue[bytes | str | None] = asyncio.Queue()

    def push(self, item: bytes | str | None) -> None:
        self._incoming.put_nowait(item)

    async def send_json(self, payload: Mapping[str, Any]) -> None:
        data = dict(payload)
        self.sent.append(data)
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        kind = data.get("type")
        action = data.get("action")
        if kind == "text":
            self._incoming.put_nowait(
                json.dumps(
                    {
                        "audio": base64.b64encode(b"\x01\x00" * (self._frame_bytes // 2)).decode("ascii"),
                        "text": str(data.get("text", "")),
                        "done": False,
                    }
                )
            )
        elif action == "continue-task":
            self._incoming.put_nowait(b"\x02\x00" * (self._frame_bytes // 2))
        elif kind == "flush" or action == "finish-task":
            self._incoming.put_nowait(json.dumps({"done": True}))
        elif kind == "cancel" or action == "cancel-task" or data.get("cancel"):
            self._incoming.put_nowait(None)

    async def receive(self) -> bytes | str | None:
        return await self._incoming.get()

    async def close(self) -> None:
        self.closed = True
        self._incoming.put_nowait(None)


class _FakeConnector:
    def __init__(self, *, frame_bytes: int = 1920, delay_s: float = 0.0) -> None:
        self.connections: list[_FakeWebSocketConnection] = []
        self.warmed = False
        self.closed = False
        self._frame_bytes = frame_bytes
        self._delay_s = delay_s

    async def warmup(self) -> None:
        self.warmed = True

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> _FakeWebSocketConnection:
        conn = _FakeWebSocketConnection(frame_bytes=self._frame_bytes, delay_s=self._delay_s)
        self.connections.append(conn)
        return conn

    async def aclose(self) -> None:
        self.closed = True


class _ChunkedLLM:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    def __init__(self, chunks: list[str], *, delay_s: float = 0.0) -> None:
        self._chunks = chunks
        self._delay_s = delay_s

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        for chunk in self._chunks:
            if self._delay_s > 0:
                await asyncio.sleep(self._delay_s)
            yield chunk


def test_config_validation_and_headers() -> None:
    cfg = StreamingInputTTSConfig(url=_WS_URL, api_key="secret", protocol="elevenlabs")
    assert cfg.request_headers() == {"xi-api-key": "secret"}

    bearer_cfg = StreamingInputTTSConfig(
        url=_WS_URL,
        api_key="tok",
        protocol="cosyvoice",
        headers=(("X-Trace", "1"),),
    )
    assert bearer_cfg.request_headers() == {"X-Trace": "1", "Authorization": "Bearer tok"}

    with pytest.raises(ValueError, match="ws or wss"):
        StreamingInputTTSConfig(url="://".join(("http", "tts.local:9000/stream")))
    with pytest.raises(ValueError, match="unsupported"):
        StreamingInputTTSConfig(url=_WS_URL, protocol="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sample_rate"):
        StreamingInputTTSConfig(url=_WS_URL, sample_rate=0)
    with pytest.raises(ValueError, match="channels"):
        StreamingInputTTSConfig(url=_WS_URL, channels=0)
    with pytest.raises(ValueError, match="frame_bytes"):
        StreamingInputTTSConfig(url=_WS_URL, frame_bytes=3)
    with pytest.raises(ValueError, match="connect_timeout_s"):
        StreamingInputTTSConfig(url=_WS_URL, connect_timeout_s=0)


def test_protocol_codecs() -> None:
    raw_pcm = b"\x01\x00" * 10
    b64_pcm = base64.b64encode(raw_pcm).decode("ascii")

    # json-pcm
    json_cfg = StreamingInputTTSConfig(url=_WS_URL, protocol="json-pcm", voice="v1", model="m1")
    assert encode_text_payload(json_cfg, "hi", round_id="r1") == {
        "type": "text",
        "round_id": "r1",
        "text": "hi",
        "voice": "v1",
        "model": "m1",
    }
    assert encode_text_payload(json_cfg, "", round_id="r1", is_flush=True) == {
        "type": "flush",
        "round_id": "r1",
    }
    assert encode_cancel_payload(json_cfg, round_id="r1") == {"type": "cancel", "round_id": "r1"}
    decoded = decode_wire_message(json_cfg, json.dumps({"audio": b64_pcm, "text": "hi", "done": True}))
    assert decoded.pcm == raw_pcm
    assert decoded.text == "hi"
    assert decoded.done is True
    assert decode_wire_message(json_cfg, raw_pcm).pcm == raw_pcm
    assert decode_wire_message(json_cfg, "[]").pcm == b""

    # cartesia
    cartesia_cfg = StreamingInputTTSConfig(url=_WS_URL, protocol="cartesia", voice="cv", model="cm")
    payload = encode_text_payload(cartesia_cfg, "hello", round_id="r2")
    assert payload["continue"] is True
    assert payload["transcript"] == "hello"
    assert payload["voice"] == {"mode": "id", "id": "cv"}
    assert encode_cancel_payload(cartesia_cfg, round_id="r2") == {"context_id": "r2", "cancel": True}
    cartesia_msg = decode_wire_message(cartesia_cfg, json.dumps({"data": b64_pcm, "done": False}))
    assert cartesia_msg.pcm == raw_pcm
    assert cartesia_msg.done is False

    # elevenlabs
    el_cfg = StreamingInputTTSConfig(url=_WS_URL, protocol="elevenlabs", voice="ev", model="em")
    assert encode_text_payload(el_cfg, "yo", round_id="r3")["flush"] is False
    assert encode_text_payload(el_cfg, "yo", round_id="r3", is_flush=True)["text"] == ""
    assert encode_cancel_payload(el_cfg, round_id="r3") == {"text": "", "cancel": True}
    assert decode_wire_message(el_cfg, json.dumps({"audio": b64_pcm, "isFinal": True})).done is True

    # cosyvoice
    cv_cfg = StreamingInputTTSConfig(url=_WS_URL, protocol="cosyvoice", voice="zh", model="turbo")
    assert encode_text_payload(cv_cfg, "你好", round_id="r4")["action"] == "continue-task"
    assert encode_text_payload(cv_cfg, "", round_id="r4", is_flush=True)["action"] == "finish-task"
    assert encode_cancel_payload(cv_cfg, round_id="r4") == {"action": "cancel-task", "task_id": "r4"}
    assert decode_wire_message(cv_cfg, json.dumps({"event": "task-finished"})).done is True


def test_agent_session_streaming_tts_barge_in_zero_stale_frames_and_playout_truth() -> None:
    async def run() -> None:
        events: list[SessionEvent] = []
        emitted_frames: list[AudioFrame] = []
        connector = _FakeConnector(frame_bytes=960)
        provider = WebSocketStreamingTTSProvider(
            StreamingInputTTSConfig(url=_WS_URL, protocol="json-pcm", frame_bytes=960),
            connector=connector,
        )
        assert provider.capabilities.streaming_input is True
        assert provider.capabilities.cancellation is CancellationMode.NATIVE

        first_frame_seen = asyncio.Event()

        async def emit(event: SessionEvent) -> None:
            events.append(event)

        async def emit_audio(frame: AudioFrame) -> None:
            emitted_frames.append(frame)
            first_frame_seen.set()

        session = AgentSession(
            "sess-stream",
            llm=_ChunkedLLM(["你好，", "这里是", "流式语音测试。", "这是第二句。"], delay_s=0.04),
            tts=provider,
            emit=emit,
            emit_audio=emit_audio,
            own_providers=True,
        )
        await session.warmup()
        assert connector.warmed is True

        turn_id = await session.start_turn("测试流式打断")
        await asyncio.wait_for(first_frame_seen.wait(), timeout=1.0)
        assert len(emitted_frames) >= 1
        assert emitted_frames[0].text == "你好，"

        # Acknowledge playback of the first frame only, then interrupt mid-stream.
        first_frame = emitted_frames[0]
        await session.acknowledge_playback_started(turn_id, first_frame.frame_id)
        snap = await session.acknowledge_played(turn_id, first_frame.frame_id)
        assert snap.played_ms > 0
        assert snap.played_text == "你好，"

        count_before_cancel = len(emitted_frames)
        cancelled_turn = await session.interrupt(reason="user_barge_in")
        await session.wait_event_sink_idle()
        assert cancelled_turn == turn_id
        assert any(isinstance(e, TurnCancelledEvent) for e in events)

        # Push a stale frame on the fake wire after cancel; runtime must emit zero extra frames.
        conn = connector.connections[0]
        assert conn.closed is True
        assert any(msg.get("type") == "cancel" for msg in conn.sent)
        conn.push(json.dumps({"audio": base64.b64encode(b"\x09\x00" * 480).decode("ascii"), "text": "脏帧"}))
        await asyncio.sleep(0.05)
        assert len(emitted_frames) == count_before_cancel

        # Playout Truth reconciled only the actually played text into conversation history.
        assert len(session.conversation_history) == 1
        assert session.conversation_history[0].assistant == "你好， [interrupted]"

        await session.close()
        assert connector.closed is True

    asyncio.run(run())


def test_streaming_tts_eliminates_sentence_buffer_wait() -> None:
    async def run() -> None:
        streaming_connector = _FakeConnector(frame_bytes=960)
        streaming_tts = WebSocketStreamingTTSProvider(
            StreamingInputTTSConfig(url=_WS_URL, protocol="cosyvoice", frame_bytes=960),
            connector=streaming_connector,
        )
        streaming_events: list[SessionEvent] = []
        streaming_frames: list[AudioFrame] = []

        async def s_emit(event: SessionEvent) -> None:
            streaming_events.append(event)

        async def s_audio(frame: AudioFrame) -> None:
            streaming_frames.append(frame)

        session = AgentSession(
            "sess-fast",
            llm=_ChunkedLLM(["第一块", "第二块", "第三块", "收尾。"], delay_s=0.05),
            tts=streaming_tts,
            emit=s_emit,
            emit_audio=s_audio,
        )
        await session.warmup()
        turn_id = await session.start_turn("快一点")
        await session.wait_turn(turn_id)
        await session.wait_event_sink_idle()

        assert len(streaming_frames) == 4
        # Without SentenceBuffer, llm_first_sentence fires on the very first text chunk.
        latency_events = [e for e in streaming_events if isinstance(e, TurnLatencyEvent)]
        assert latency_events
        final_latency = latency_events[-1]
        first_sentence_ms = final_latency.milestones_ms["llm_first_sentence"]
        first_text_ms = final_latency.milestones_ms["llm_first_text"]
        assert abs(first_sentence_ms - first_text_ms) < 5.0
        assert session.conversation_history[-1].assistant == "第一块第二块第三块收尾。"
        await session.close()

    asyncio.run(run())


def test_stream_edge_cases_and_aiohttp_wrapper() -> None:
    import types

    from open_voice_agent.tts.streaming import _AiohttpWebSocketConnection

    async def run() -> None:
        cfg = StreamingInputTTSConfig(url=_WS_URL, protocol="json-pcm", frame_bytes=4)
        conn = _FakeWebSocketConnection(frame_bytes=8)
        provider = WebSocketStreamingTTSProvider(cfg, connector=_FakeConnector(frame_bytes=8))
        stream = await provider.open_stream(round_id="edge-1")
        await stream.send_text("")
        await stream.send_text("ab")
        await stream.flush()
        # Flush twice is a no-op; send after flush is a no-op.
        await stream.flush()
        await stream.send_text("ignored")
        frames = [f async for f in stream.frames()]
        assert len(frames) == 2
        assert frames[0].payload
        assert frames[1].text == ""
        await stream.cancel()
        # Cancel twice and close twice are idempotent.
        await stream.cancel()
        await stream.aclose()
        await stream.aclose()
        await conn.close()

        # Verify minimal aiohttp connection wrapper without network.
        class _FakeMsg:
            def __init__(self, msg_type: Any, data: Any = None) -> None:
                self.type = msg_type
                self.data = data

        fake_aiohttp = types.ModuleType("aiohttp")

        class _WSMsgType:
            BINARY = 1
            TEXT = 2
            CLOSE = 3
            CLOSING = 4
            CLOSED = 5
            ERROR = 6

        fake_aiohttp.WSMsgType = _WSMsgType  # type: ignore[attr-defined]

        class _FakeWs:
            def __init__(self) -> None:
                self.sent: list[dict[str, Any]] = []
                self.closed = False
                self._msgs = [
                    _FakeMsg(_WSMsgType.BINARY, b"\x01\x02"),
                    _FakeMsg(_WSMsgType.TEXT, '{"done": true}'),
                    _FakeMsg(_WSMsgType.CLOSE),
                ]

            async def send_json(self, payload: dict[str, Any]) -> None:
                self.sent.append(payload)

            async def receive(self) -> _FakeMsg:
                return self._msgs.pop(0)

            async def close(self) -> None:
                self.closed = True

        import sys

        prev = sys.modules.get("aiohttp")
        sys.modules["aiohttp"] = fake_aiohttp
        try:
            ws = _FakeWs()
            wrapped = _AiohttpWebSocketConnection(ws)
            await wrapped.send_json({"type": "text", "text": "hi"})
            assert await wrapped.receive() == b"\x01\x02"
            assert await wrapped.receive() == '{"done": true}'
            assert await wrapped.receive() is None
            await wrapped.close()
            await wrapped.close()
            await wrapped.send_json({"ignored": True})
            assert await wrapped.receive() is None
            assert ws.closed is True
        finally:
            if prev is None:
                sys.modules.pop("aiohttp", None)
            else:
                sys.modules["aiohttp"] = prev

    asyncio.run(run())


def test_aiohttp_connector_and_error_swallowing_paths() -> None:
    import sys
    import types

    from open_voice_agent.tts.streaming import _AiohttpWebSocketConnector

    async def run() -> None:
        fake_aiohttp = types.ModuleType("aiohttp")

        class _WSMsgType:
            BINARY = 1
            TEXT = 2
            CLOSE = 3
            CLOSING = 4
            CLOSED = 5
            ERROR = 6
            PING = 7

        class _FakeWs:
            def __init__(self) -> None:
                self.closed = False

            async def receive(self) -> Any:
                return types.SimpleNamespace(type=_WSMsgType.PING, data=b"")

            async def close(self) -> None:
                self.closed = True

        class _FakeSession:
            def __init__(self) -> None:
                self.closed = False
                self.connected_urls: list[str] = []

            async def ws_connect(self, url: str, *, headers: dict[str, str], timeout: float) -> _FakeWs:
                del headers, timeout
                self.connected_urls.append(url)
                return _FakeWs()

            async def close(self) -> None:
                self.closed = True

        fake_aiohttp.WSMsgType = _WSMsgType  # type: ignore[attr-defined]
        fake_aiohttp.ClientSession = _FakeSession  # type: ignore[attr-defined]

        prev = sys.modules.get("aiohttp")
        sys.modules["aiohttp"] = fake_aiohttp
        try:
            connector = _AiohttpWebSocketConnector()
            await connector.warmup()
            conn = await connector.connect(_WS_URL, headers={"X-Test": "1"}, timeout_s=2.0)
            assert await conn.receive() is None
            await conn.close()
            await connector.aclose()
        finally:
            if prev is None:
                sys.modules.pop("aiohttp", None)
            else:
                sys.modules["aiohttp"] = prev

        # Error-swallowing cancel/close paths on flaky WebSocket connections
        class _BrokenConn:
            async def send_json(self, payload: Mapping[str, Any]) -> None:
                del payload
                raise RuntimeError("socket gone")

            async def receive(self) -> bytes | str | None:
                return None

            async def close(self) -> None:
                raise RuntimeError("already dead")

        class _BrokenConnector:
            async def connect(self, url: str, *, headers: Mapping[str, str], timeout_s: float) -> _BrokenConn:
                del url, headers, timeout_s
                return _BrokenConn()

        provider = WebSocketStreamingTTSProvider(
            StreamingInputTTSConfig(url=_WS_URL, protocol="cartesia"),
            connector=_BrokenConnector(),
        )
        # No-op warmup/aclose when custom connector omits those methods
        await provider.warmup()
        stream = await provider.open_stream(round_id="broken-1")
        assert [f async for f in stream.frames()] == []
        await stream.cancel()
        await provider.aclose()

        # Minimal payloads without optional voice/model fields
        for proto in ("cartesia", "elevenlabs", "cosyvoice", "json-pcm"):
            minimal_cfg = StreamingInputTTSConfig(url=_WS_URL, protocol=proto)
            assert encode_text_payload(minimal_cfg, "ok", round_id="r0")

    asyncio.run(run())
