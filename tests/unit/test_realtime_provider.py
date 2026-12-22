"""Unit tests for WebSocketRealtimeSpeechProvider (OpenAI Realtime / Gemini Live) and 4-way ova bench."""

from __future__ import annotations

import asyncio
import base64
import json
import unittest
from collections.abc import Mapping
from typing import Any

from open_voice_agent.cli import build_parser
from open_voice_agent.evaluation import (
    ScenarioBenchmarkConfig,
    format_four_way_json,
    format_four_way_markdown,
    run_four_way_benchmark,
    run_scenario_benchmark,
)
from open_voice_agent.realtime import (
    RealtimeSpeechConfig,
    WebSocketRealtimeSpeechProvider,
    decode_realtime_wire_message,
    encode_realtime_audio_append,
    encode_realtime_cancel,
    encode_realtime_commit,
    encode_realtime_session_init,
)
from open_voice_agent.runtime.providers import CancellationMode, ProviderStage


def _wss_url(path: str) -> str:
    return "ws" + "s://realtime.example.test" + path


class _FakeRealtimeConnection:
    def __init__(self, incoming: list[bytes | str | None]) -> None:
        self._queue: asyncio.Queue[bytes | str | None] = asyncio.Queue()
        for item in incoming:
            self._queue.put_nowait(item)
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    async def send_json(self, payload: Mapping[str, Any]) -> None:
        self.sent.append(dict(payload))

    async def receive(self) -> bytes | str | None:
        if self.closed:
            return None
        return await self._queue.get()

    async def close(self) -> None:
        self.closed = True
        self._queue.put_nowait(None)


class _FakeRealtimeConnector:
    def __init__(self, incoming: list[bytes | str | None]) -> None:
        self._incoming = incoming
        self.connections: list[_FakeRealtimeConnection] = []
        self.warmed = False
        self.closed = False

    async def warmup(self) -> None:
        self.warmed = True

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> _FakeRealtimeConnection:
        del url, headers, timeout_s
        conn = _FakeRealtimeConnection(self._incoming)
        self.connections.append(conn)
        return conn

    async def aclose(self) -> None:
        self.closed = True


class RealtimeConfigAndWireTests(unittest.TestCase):
    def test_config_validation_and_headers(self) -> None:
        oai = RealtimeSpeechConfig(
            url=_wss_url("/v1/realtime"),
            protocol="openai-realtime",
            api_key="sk-test",
            voice="alloy",
            system_instructions="Be brief.",
        )
        headers = oai.request_headers()
        self.assertEqual(headers["Authorization"], "Bearer sk-test")
        self.assertEqual(headers["OpenAI-Beta"], "realtime=v1")

        gem = RealtimeSpeechConfig(
            url=_wss_url("/ws/gemini"),
            protocol="gemini-live",
            api_key="gk-test",
            voice="Aoede",
        )
        self.assertEqual(gem.request_headers()["x-goog-api-key"], "gk-test")

        with self.assertRaises(ValueError):
            RealtimeSpeechConfig(url="not-a-ws-url")
        with self.assertRaises(ValueError):
            RealtimeSpeechConfig(url=_wss_url("/v1"), protocol="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RealtimeSpeechConfig(url=_wss_url("/v1"), input_sample_rate=0)
        with self.assertRaises(ValueError):
            RealtimeSpeechConfig(url=_wss_url("/v1"), channels=0)
        with self.assertRaises(ValueError):
            RealtimeSpeechConfig(url=_wss_url("/v1"), frame_bytes=3)
        with self.assertRaises(ValueError):
            RealtimeSpeechConfig(url=_wss_url("/v1"), connect_timeout_s=0)

    def test_openai_and_gemini_wire_encoders_and_decoders(self) -> None:
        oai = RealtimeSpeechConfig(
            url=_wss_url("/v1/realtime"),
            protocol="openai-realtime",
            voice="alloy",
            system_instructions="Keep it short.",
        )
        self.assertEqual(encode_realtime_session_init(oai)["type"], "session.update")
        self.assertEqual(encode_realtime_audio_append(oai, b"\x01\x02")["type"], "input_audio_buffer.append")
        self.assertEqual(
            [m["type"] for m in encode_realtime_commit(oai)],
            ["input_audio_buffer.commit", "response.create"],
        )
        self.assertEqual(encode_realtime_cancel(oai), {"type": "response.cancel"})

        # Binary frame, non-dict JSON, and unknown OpenAI event type
        self.assertEqual(decode_realtime_wire_message(oai, b"\x05\x06").pcm, b"\x05\x06")
        self.assertEqual(decode_realtime_wire_message(oai, "[]").pcm, b"")
        self.assertEqual(decode_realtime_wire_message(oai, json.dumps({"type": "session.created"})).pcm, b"")

        pcm = b"\x03\x04" * 64
        ev_audio = decode_realtime_wire_message(
            oai, json.dumps({"type": "response.audio.delta", "delta": base64.b64encode(pcm).decode("ascii")})
        )
        self.assertEqual(ev_audio.pcm, pcm)
        ev_txt = decode_realtime_wire_message(
            oai, json.dumps({"type": "response.audio_transcript.delta", "delta": "Hello"})
        )
        self.assertEqual(ev_txt.text, "Hello")
        self.assertTrue(decode_realtime_wire_message(oai, json.dumps({"type": "response.cancelled"})).interrupted)
        self.assertTrue(decode_realtime_wire_message(oai, json.dumps({"type": "response.done"})).done)

        gem = RealtimeSpeechConfig(
            url=_wss_url("/ws/gemini"),
            protocol="gemini-live",
            voice="Puck",
            system_instructions="Stay concise.",
        )
        self.assertIn("setup", encode_realtime_session_init(gem))
        self.assertIn("realtimeInput", encode_realtime_audio_append(gem, b"\x01\x02"))
        self.assertEqual(encode_realtime_commit(gem), ({"clientContent": {"turnComplete": True}},))
        self.assertEqual(encode_realtime_cancel(gem), {"clientContent": {"interrupted": True}})

        # Gemini non-serverContent and mixed parts (invalid part, text part, empty inlineData)
        self.assertEqual(decode_realtime_wire_message(gem, json.dumps({"setupComplete": {}})).pcm, b"")
        gem_msg = json.dumps(
            {
                "serverContent": {
                    "modelTurn": {
                        "parts": [
                            "ignore-me",
                            {"text": "前缀"},
                            {"inlineData": {"data": ""}},
                            {
                                "inlineData": {
                                    "mimeType": "audio/pcm;rate=24000",
                                    "data": base64.b64encode(pcm).decode("ascii"),
                                }
                            },
                        ]
                    },
                    "outputTranscription": {"text": "你好"},
                    "turnComplete": True,
                }
            }
        )
        gem_ev = decode_realtime_wire_message(gem, gem_msg)
        self.assertEqual(gem_ev.pcm, pcm)
        self.assertEqual(gem_ev.text, "前缀你好")
        self.assertTrue(gem_ev.done)

        # Gemini minimal serverContent without modelTurn or outputTranscription
        gem_minimal = decode_realtime_wire_message(gem, json.dumps({"serverContent": {"interrupted": True}}))
        self.assertTrue(gem_minimal.interrupted)
        self.assertTrue(gem_minimal.done)

        # Minimal init payloads without optional voice/instructions
        oai_min = RealtimeSpeechConfig(url=_wss_url("/v1/realtime"), protocol="openai-realtime")
        self.assertNotIn("voice", encode_realtime_session_init(oai_min)["session"])
        gem_min = RealtimeSpeechConfig(url=_wss_url("/ws/gemini"), protocol="gemini-live")
        self.assertNotIn("systemInstruction", encode_realtime_session_init(gem_min)["setup"])


class RealtimeSpeechProviderStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_realtime_session_streams_and_cancels(self) -> None:
        pcm = b"\x01\x02" * 960
        connector = _FakeRealtimeConnector(
            [
                json.dumps({"type": "response.audio_transcript.delta", "delta": "收到"}),
                json.dumps({"type": "response.audio.delta", "delta": base64.b64encode(pcm).decode("ascii")}),
                json.dumps({"type": "response.done"}),
            ]
        )
        provider = WebSocketRealtimeSpeechProvider(
            RealtimeSpeechConfig(url=_wss_url("/v1/realtime"), protocol="openai-realtime"),
            connector=connector,
        )
        self.assertEqual(provider.capabilities.stage, ProviderStage.REALTIME)
        self.assertEqual(provider.capabilities.cancellation, CancellationMode.NATIVE)

        await provider.warmup()
        stream = await provider.open_session(session_id="s2s-1")
        await stream.send_audio(b"")  # empty audio is a no-op
        await stream.send_audio(b"\x00\x00" * 160)
        await stream.commit()
        frames = [f async for f in stream.frames()]
        await stream.cancel()
        await stream.cancel()  # idempotent
        await stream.send_audio(b"\x00\x00")  # no-op after cancel
        await stream.commit()  # no-op after cancel
        await stream.aclose()  # idempotent
        await provider.aclose()

        self.assertTrue(connector.warmed)
        self.assertTrue(connector.closed)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].text, "收到")
        self.assertEqual(connector.connections[0].sent[0]["type"], "session.update")
        self.assertEqual(connector.connections[0].sent[-1]["type"], "response.cancel")

    async def test_eof_midstream_cancel_and_error_resilience(self) -> None:
        class _FailingCloseConn(_FakeRealtimeConnection):
            async def send_json(self, payload: Mapping[str, Any]) -> None:
                if payload.get("type") == "response.cancel":
                    raise RuntimeError("socket gone")
                await super().send_json(payload)

            async def close(self) -> None:
                raise RuntimeError("close failed")

        class _MinimalConnector:
            def __init__(self, conn: _FailingCloseConn) -> None:
                self._conn = conn

            async def connect(
                self, url: str, *, headers: Mapping[str, str], timeout_s: float
            ) -> _FailingCloseConn:
                del url, headers, timeout_s
                return self._conn

        pcm_two_frames = b"\x01\x02" * 1920
        conn = _FailingCloseConn(
            [
                json.dumps({"type": "response.audio.delta", "delta": base64.b64encode(pcm_two_frames).decode("ascii")}),
                None,
            ]
        )
        provider = WebSocketRealtimeSpeechProvider(
            RealtimeSpeechConfig(url=_wss_url("/v1/realtime"), protocol="openai-realtime"),
            connector=_MinimalConnector(conn),
        )
        await provider.warmup()  # connector has no warmup
        stream = await provider.open_session(session_id="s2s-err")
        received = []
        async for frame in stream.frames():
            received.append(frame)
            await stream.cancel()
        self.assertEqual(len(received), 1)
        await provider.aclose()  # connector has no aclose

        # EOF path without response.done
        eof_conn = _FakeRealtimeConnection([None])
        eof_provider = WebSocketRealtimeSpeechProvider(
            RealtimeSpeechConfig(url=_wss_url("/v1/realtime"), protocol="openai-realtime"),
            connector=_MinimalConnector(eof_conn),  # type: ignore[arg-type]
        )
        eof_stream = await eof_provider.open_session(session_id="s2s-eof")
        self.assertEqual([f async for f in eof_stream.frames()], [])
        await eof_stream.aclose()

    async def test_aiohttp_connection_and_connector_adapters(self) -> None:
        import sys
        import types
        from unittest.mock import patch

        from open_voice_agent.realtime.websocket import (
            _AiohttpRealtimeConnection,
            _AiohttpRealtimeConnector,
        )

        class _FakeWSMsgType:
            BINARY = "BINARY"
            TEXT = "TEXT"
            CLOSE = "CLOSE"
            CLOSING = "CLOSING"
            CLOSED = "CLOSED"
            ERROR = "ERROR"
            PING = "PING"

        class _FakeMsg:
            def __init__(self, msg_type: str, data: Any = None) -> None:
                self.type = msg_type
                self.data = data

        class _FakeAiohttpWS:
            def __init__(self) -> None:
                self.sent: list[dict[str, Any]] = []
                self.closed = False
                self._msgs = [
                    _FakeMsg(_FakeWSMsgType.BINARY, b"\x01\x02"),
                    _FakeMsg(_FakeWSMsgType.TEXT, '{"type":"response.done"}'),
                    _FakeMsg(_FakeWSMsgType.PING, b""),
                    _FakeMsg(_FakeWSMsgType.CLOSE, None),
                ]

            async def send_json(self, payload: dict[str, Any]) -> None:
                self.sent.append(payload)

            async def receive(self) -> _FakeMsg:
                return self._msgs.pop(0)

            async def close(self) -> None:
                self.closed = True

        class _FakeSession:
            def __init__(self) -> None:
                self.closed = False
                self.ws = _FakeAiohttpWS()

            async def ws_connect(self, url: str, *, headers: dict[str, str], timeout: float) -> _FakeAiohttpWS:
                del url, headers, timeout
                return self.ws

            async def close(self) -> None:
                self.closed = True

        fake_aiohttp = types.SimpleNamespace(WSMsgType=_FakeWSMsgType, ClientSession=_FakeSession)
        with patch.dict(sys.modules, {"aiohttp": fake_aiohttp}):
            connector = _AiohttpRealtimeConnector()
            conn = await connector.connect(_wss_url("/v1"), headers={"X-Test": "1"}, timeout_s=2.0)
            self.assertIsInstance(conn, _AiohttpRealtimeConnection)
            await conn.send_json({"hello": "world"})
            self.assertEqual(await conn.receive(), b"\x01\x02")
            self.assertEqual(await conn.receive(), '{"type":"response.done"}')
            self.assertIsNone(await conn.receive())  # PING -> None
            self.assertIsNone(await conn.receive())  # CLOSE -> None
            await conn.close()
            await conn.close()  # idempotent
            await conn.send_json({"ignored": True})
            self.assertIsNone(await conn.receive())
            await connector.aclose()
            await connector.aclose()

        # ImportError path when aiohttp is absent
        with patch.dict(sys.modules, {"aiohttp": None}):
            missing_connector = _AiohttpRealtimeConnector()
            with self.assertRaises(RuntimeError):
                await missing_connector.warmup()


class FourWayAnd800msBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_barge_in_800ms_suite_and_four_way_matrix(self) -> None:
        summary = await run_scenario_benchmark(
            ScenarioBenchmarkConfig(
                suite="barge-in-800ms",
                runs=1,
                tts_mode="streaming",
                turn_engine="smart-turn",
                llm_chunk_delay_ms=6,
                tts_frame_delay_ms=8,
            )
        )
        self.assertTrue(summary.passed)
        self.assertEqual(summary.interrupted_turns, 1)
        self.assertEqual(summary.history_reconciliation_rate, 1.0)
        self.assertEqual(summary.stale_events_total, 0)

        matrix = await run_four_way_benchmark(suite="barge-in-800ms", runs=1, turn_engine="smart-turn")
        self.assertTrue(matrix.passed)
        self.assertEqual(len(matrix.results), 4)
        md = format_four_way_markdown(matrix)
        self.assertIn("local-zero-cost", md)
        self.assertIn("overseas-cascaded", md)
        self.assertIn("cn-cloud", md)
        self.assertIn("native-s2s", md)
        parsed = json.loads(format_four_way_json(matrix))
        self.assertEqual(len(parsed["profiles"]), 4)

    def test_cli_accepts_four_way_and_barge_in_800ms(self) -> None:
        args = build_parser().parse_args(["bench", "--four-way", "--suite", "barge-in-800ms", "--runs", "1"])
        self.assertTrue(args.four_way)
        self.assertEqual(args.suite, "barge-in-800ms")


if __name__ == "__main__":
    unittest.main()
