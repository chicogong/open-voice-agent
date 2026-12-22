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
            RealtimeSpeechConfig(url=_wss_url("/v1"), input_sample_rate=0)
        with self.assertRaises(ValueError):
            RealtimeSpeechConfig(url=_wss_url("/v1"), frame_bytes=3)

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

        gem_msg = json.dumps(
            {
                "serverContent": {
                    "modelTurn": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/pcm;rate=24000",
                                    "data": base64.b64encode(pcm).decode("ascii"),
                                }
                            }
                        ]
                    },
                    "outputTranscription": {"text": "你好"},
                    "turnComplete": True,
                }
            }
        )
        gem_ev = decode_realtime_wire_message(gem, gem_msg)
        self.assertEqual(gem_ev.pcm, pcm)
        self.assertEqual(gem_ev.text, "你好")
        self.assertTrue(gem_ev.done)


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
        await stream.send_audio(b"\x00\x00" * 160)
        await stream.commit()
        frames = [f async for f in stream.frames()]
        await stream.cancel()
        await provider.aclose()

        self.assertTrue(connector.warmed)
        self.assertTrue(connector.closed)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].text, "收到")
        self.assertEqual(connector.connections[0].sent[0]["type"], "session.update")
        self.assertEqual(connector.connections[0].sent[-1]["type"], "response.cancel")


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
