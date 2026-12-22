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

            ws.push_json(
                {"type": "conversation.item.input_audio_transcription.completed", "transcript": "你好世界！"}
            )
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
