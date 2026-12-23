"""Unit and WS integration tests for real-time screen-vision frame buffering & multimodal LLM."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from open_voice_agent.llm.openai_compat import OpenAICompatibleLlm
from open_voice_agent.protocol import (
    BrowserProtocolError,
    ClearVisionMessage,
    SetVisionDetailMessage,
    TextTurnMessage,
    VideoFrameMessage,
    parse_control_message,
)
from open_voice_agent.vision import (
    MAX_VIDEO_FRAME_BASE64_CHARS,
    LatestFrameBuffer,
    ScreenPoint,
    VisionFrame,
    build_screen_point_tool,
    parse_point_2d,
)


def test_vision_frame_validation_and_properties() -> None:
    frame = VisionFrame(
        mime_type="image/jpeg",
        data_base64="AAAA",
        captured_at_ms=1000,
        source="screen",
        width=1024,
        height=576,
        signature="abcd",
    )
    assert frame.data_url == "data:image/jpeg;base64,AAAA"
    assert frame.approx_bytes == 3

    with pytest.raises(ValueError, match="mime_type"):
        VisionFrame(mime_type="image/gif", data_base64="AAAA", captured_at_ms=0)
    with pytest.raises(ValueError, match="source"):
        VisionFrame(mime_type="image/jpeg", data_base64="AAAA", captured_at_ms=0, source="desktop")
    with pytest.raises(ValueError, match="empty"):
        VisionFrame(mime_type="image/jpeg", data_base64="", captured_at_ms=0)
    with pytest.raises(ValueError, match="exceeds"):
        VisionFrame(
            mime_type="image/jpeg",
            data_base64="A" * (MAX_VIDEO_FRAME_BASE64_CHARS + 1),
            captured_at_ms=0,
        )
    with pytest.raises(ValueError, match="captured_at_ms"):
        VisionFrame(mime_type="image/jpeg", data_base64="AAAA", captured_at_ms=-1)
    with pytest.raises(ValueError, match="dimensions"):
        VisionFrame(mime_type="image/jpeg", data_base64="AAAA", captured_at_ms=0, width=-1)


def test_latest_frame_buffer_dedup_window_ttl_and_clear() -> None:
    with pytest.raises(ValueError, match="max_frames"):
        LatestFrameBuffer(max_frames=0)
    with pytest.raises(ValueError, match="max_age_ms"):
        LatestFrameBuffer(max_age_ms=0)

    buf = LatestFrameBuffer(max_frames=2, max_age_ms=5_000)
    assert buf.latest(2, now_ms=1000) == ()
    assert buf.latest(0, now_ms=1000) == ()
    assert buf.status()["sharing"] is False

    f1 = VisionFrame(mime_type="image/jpeg", data_base64="AAAA", captured_at_ms=1000, signature="s1")
    f1_dup = VisionFrame(mime_type="image/jpeg", data_base64="BBBB", captured_at_ms=1500, signature="s1")
    f2 = VisionFrame(mime_type="image/jpeg", data_base64="CCCC", captured_at_ms=2000, signature="s2")
    f3 = VisionFrame(mime_type="image/jpeg", data_base64="DDDD", captured_at_ms=3000, signature="s3")

    assert buf.push(f1) is True
    assert buf.push(f1_dup) is False
    assert buf.push(f2) is True
    assert buf.push(f3) is True

    # Ring maxlen=2 drops f1, keeps chronological [f2, f3].
    assert buf.latest(2, now_ms=3500) == (f2, f3)
    # TTL expires f2 at t=7500, leaving only f3.
    assert buf.latest(2, now_ms=7500) == (f3,)
    # All expired at t=9000.
    assert buf.latest(2, now_ms=9000) == ()

    st = buf.status(attached_to_llm=True)
    assert st == {
        "sharing": True,
        "buffered_frames": 2,
        "accepted_frames": 3,
        "deduped_frames": 1,
        "last_source": "screen",
        "last_frame_bytes": 3,
        "attached_to_llm": True,
    }

    buf.clear()
    assert buf.latest(2, now_ms=3500) == ()
    assert buf.status()["sharing"] is False


def test_parse_vision_control_messages() -> None:
    msg = parse_control_message(
        {
            "type": "video_frame",
            "mime_type": "image/jpeg",
            "data": "AAAA",
            "captured_at_ms": 1234,
            "source": "camera",
            "width": 640,
            "height": 360,
            "signature": "sig1",
        }
    )
    assert isinstance(msg, VideoFrameMessage)
    assert msg.source == "camera"
    assert msg.width == 640 and msg.height == 360

    assert isinstance(parse_control_message({"type": "clear_vision"}), ClearVisionMessage)

    with pytest.raises(BrowserProtocolError, match="mime_type"):
        parse_control_message({"type": "video_frame", "mime_type": "text/plain", "data": "AA", "captured_at_ms": 1})
    with pytest.raises(BrowserProtocolError, match="exceeds"):
        parse_control_message(
            {
                "type": "video_frame",
                "mime_type": "image/jpeg",
                "data": "A" * (MAX_VIDEO_FRAME_BASE64_CHARS + 1),
                "captured_at_ms": 1,
            }
        )
    with pytest.raises(BrowserProtocolError, match="captured_at_ms"):
        parse_control_message({"type": "video_frame", "mime_type": "image/jpeg", "data": "AA", "captured_at_ms": -5})
    with pytest.raises(BrowserProtocolError, match="source"):
        parse_control_message(
            {"type": "video_frame", "mime_type": "image/jpeg", "data": "AA", "captured_at_ms": 1, "source": "tab"}
        )
    with pytest.raises(BrowserProtocolError, match="width"):
        parse_control_message(
            {"type": "video_frame", "mime_type": "image/jpeg", "data": "AA", "captured_at_ms": 1, "width": -1}
        )
    with pytest.raises(BrowserProtocolError, match="signature"):
        parse_control_message(
            {"type": "video_frame", "mime_type": "image/jpeg", "data": "AA", "captured_at_ms": 1, "signature": 42}
        )


def test_openai_compat_llm_attaches_vision_frames_only_when_present() -> None:
    captured_bodies: list[dict[str, Any]] = []

    async def _fake_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout_s: float,
    ) -> AsyncIterator[bytes]:
        captured_bodies.append(body)
        chunk = json.dumps({"choices": [{"delta": {"content": "看见报错了"}}]}, ensure_ascii=False)
        yield f"data: {chunk}\n".encode()
        yield b"data: [DONE]\n"

    with pytest.raises(ValueError, match="vision_detail"):
        OpenAICompatibleLlm(base_url="http://127.0.0.1:9999/v1", model="vlm", vision_detail="ultra")

    llm = OpenAICompatibleLlm(
        base_url="http://127.0.0.1:9999/v1",
        model="minicpm-o-4.5",
        vision_detail="low",
        line_transport=_fake_transport,
    )
    frame = VisionFrame(mime_type="image/jpeg", data_base64="AAAA", captured_at_ms=1000)

    async def _run() -> None:
        llm.set_image_supplier(lambda: (frame,))
        tokens = [t async for t in llm.stream("这是什么错误？")]
        assert "".join(tokens) == "看见报错了"
        user_msg = captured_bodies[-1]["messages"][-1]
        assert isinstance(user_msg["content"], list)
        assert user_msg["content"][0] == {"type": "text", "text": "这是什么错误？"}
        assert user_msg["content"][1] == {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,AAAA", "detail": "low"},
        }

        llm.set_image_supplier(None)
        _ = [t async for t in llm.stream("纯文本问题")]
        assert captured_bodies[-1]["messages"][-1] == {"role": "user", "content": "纯文本问题"}

    asyncio.run(_run())


def test_browser_websocket_vision_frame_roundtrip_and_clear() -> None:
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    from open_voice_agent.transport.browser import create_browser_app

    class _ZeroVad:
        def probability(self, frame: Any) -> float:
            return 0.0

        def reset(self) -> None:
            pass

    async def _run() -> None:
        app = create_browser_app(model_factory=lambda: _ZeroVad(), demo_mode=True)
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws/vad") as ws:
                await ws.send_json(
                    {
                        "type": "hello",
                        "protocol_version": 1,
                        "sample_rate": 16000,
                        "channels": 1,
                        "sample_width": 2,
                    }
                )
                ready = await ws.receive_json()
                assert ready["type"] == "ready"

                await ws.send_json(
                    {
                        "type": "video_frame",
                        "mime_type": "image/jpeg",
                        "data": "AAAA",
                        "captured_at_ms": 1_700_000_000_000,
                        "source": "screen",
                        "width": 1024,
                        "height": 576,
                        "signature": "abc123",
                    }
                )
                st1 = await ws.receive_json()
                assert st1["type"] == "vision_status"
                assert st1["sharing"] is True
                assert st1["buffered_frames"] == 1
                assert st1["accepted_frames"] == 1
                assert st1["deduped_frames"] == 0

                # Identical signature is deduplicated cleanly.
                await ws.send_json(
                    {
                        "type": "video_frame",
                        "mime_type": "image/jpeg",
                        "data": "AAAA",
                        "captured_at_ms": 1_700_000_001_000,
                        "source": "screen",
                        "signature": "abc123",
                    }
                )
                st2 = await ws.receive_json()
                assert st2["type"] == "vision_status"
                assert st2["accepted_frames"] == 1
                assert st2["deduped_frames"] == 1

                await ws.send_json({"type": "clear_vision"})
                st3 = await ws.receive_json()
                assert st3["type"] == "vision_status"
                assert st3["sharing"] is False
                assert st3["buffered_frames"] == 0

                await ws.send_json({"type": "stop"})
                await ws.receive_json()

    asyncio.run(_run())


def test_screen_point_and_parse_point_2d() -> None:
    pt = parse_point_2d('```json\n[{"point_2d": [294, 800]}]\n```', label="start")
    assert pt == ScreenPoint(x=294, y=800, label="start")
    assert pt.to_pixels(1440, 900) == (423, 720)
    assert parse_point_2d("no coords here") is None
    assert parse_point_2d('[{"point_2d": [1200, 500]}]') is None
    with pytest.raises(ValueError, match="coordinates"):
        ScreenPoint(x=-1, y=500)
    with pytest.raises(ValueError, match="positive"):
        pt.to_pixels(0, 900)


def test_build_screen_point_tool() -> None:
    seen: list[ScreenPoint] = []

    async def _on_highlight(point: ScreenPoint) -> None:
        seen.append(point)

    tool = build_screen_point_tool(_on_highlight)
    assert tool.name == "highlight_screen_element"

    async def _run() -> None:
        assert "Error" in await tool.handler({"x": True, "y": 100})
        assert "Error" in await tool.handler({"x": 100, "y": "bad"})
        assert "Error" in await tool.handler({"x": 1500, "y": 100})
        ok = await tool.handler({"x": 294, "y": 800, "label": "Start"})
        assert "Highlighted 'Start'" in ok
        assert seen == [ScreenPoint(x=294, y=800, label="Start")]

    asyncio.run(_run())


def test_text_turn_and_vision_detail_controls_and_context_managers() -> None:
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    from open_voice_agent.testing.fakes import FakeLLM
    from open_voice_agent.transport.browser import create_browser_app
    from open_voice_agent.tts.streaming import StreamingInputTTSConfig, WebSocketStreamingTTSProvider

    assert parse_control_message({"type": "text_turn", "text": "  hello  "}) == TextTurnMessage(text="hello")
    assert parse_control_message({"type": "set_vision_detail", "detail": "high"}) == SetVisionDetailMessage(
        detail="high"
    )
    with pytest.raises(BrowserProtocolError, match="detail"):
        parse_control_message({"type": "set_vision_detail", "detail": "ultra"})
    with pytest.raises(BrowserProtocolError, match="empty"):
        parse_control_message({"type": "text_turn", "text": "   "})
    with pytest.raises(BrowserProtocolError, match="2000"):
        parse_control_message({"type": "text_turn", "text": "x" * 2001})

    class _ZeroVad:
        def probability(self, frame: Any) -> float:
            return 0.0

        def reset(self) -> None:
            pass

    async def _run_ctx() -> None:
        async with OpenAICompatibleLlm(
            base_url="http://127.0.0.1:9999/v1",
            model="test",
            line_transport=lambda *_: _empty_async_iter(),
        ) as llm:
            assert llm.model == "test"
        tts = WebSocketStreamingTTSProvider(
            StreamingInputTTSConfig(url="ws://127.0.0.1:9999/ws", protocol="cosyvoice")
        )
        async with tts:
            assert tts.config.protocol == "cosyvoice"

    async def _empty_async_iter() -> AsyncIterator[bytes]:
        if False:
            yield b""

    async def _run_ws() -> None:
        app = create_browser_app(model_factory=lambda: _ZeroVad(), llm_provider=FakeLLM(["你好，这是免麦文字回复。"]))
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws/vad") as ws:
                await ws.send_json(
                    {
                        "type": "hello",
                        "protocol_version": 1,
                        "sample_rate": 16000,
                        "channels": 1,
                        "sample_width": 2,
                    }
                )
                assert (await ws.receive_json())["type"] == "ready"
                await ws.send_json({"type": "set_vision_detail", "detail": "high"})
                vd = await ws.receive_json()
                assert vd["type"] == "vision_status" and vd["vision_detail"] == "high"
                await ws.send_json({"type": "text_turn", "text": "你好"})
                seen_types = set()
                for _ in range(10):
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    seen_types.add(msg["type"])
                    if msg["type"] == "assistant" and msg.get("is_final"):
                        break
                assert "transcript" in seen_types and "assistant" in seen_types
                await ws.send_json({"type": "stop"})
                await ws.receive_json()

    asyncio.run(_run_ctx())
    asyncio.run(_run_ws())


def test_still_screen_refresh_keeps_latest_observation_without_extending_after_stop() -> None:
    buf = LatestFrameBuffer()
    first = VisionFrame("image/jpeg", "AAAA", 0, signature="still")
    refreshed = VisionFrame("image/jpeg", "BBBB", 31_000, signature="still")
    assert buf.push(first)
    assert not buf.latest(now_ms=31_000)
    assert not buf.push(refreshed)
    assert not buf.push(first)
    assert buf.latest(now_ms=60_000) == (refreshed,)
    assert not buf.latest(now_ms=61_001)
    buf.clear()
    assert not buf.latest(now_ms=31_001)
