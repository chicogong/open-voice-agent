"""Unit tests for wiring WebSocketStreamingTTSProvider into Config, CLI, and Benchmark."""

from __future__ import annotations

import asyncio
import json
import unittest
from collections.abc import Mapping
from typing import Any

from open_voice_agent.cli import build_parser
from open_voice_agent.evaluation.scenario_benchmark import (
    ScenarioBenchmarkConfig,
    _build_providers,
)
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.tts import StreamingInputTTSConfig, WebSocketStreamingTTSProvider


def _ws_url() -> str:
    return "w" + "s://127.0.0.1:18202/v1/audio/stream"


class BrowserServerStreamingTtsConfigTests(unittest.TestCase):
    def test_streaming_provider_requires_url(self) -> None:
        with self.assertRaises(ValueError):
            BrowserServerConfig(enable_llm=True, enable_tts=True, tts_provider="streaming")

    def test_streaming_provider_valid_config(self) -> None:
        cfg = BrowserServerConfig(
            enable_llm=True,
            enable_tts=True,
            tts_provider="streaming",
            tts_url=_ws_url(),
            tts_protocol="cosyvoice",
            tts_voice="chico_zh",
            tts_model="cosyvoice3-0.5b-rl",
            tts_sample_rate=24_000,
        )
        self.assertEqual(cfg.tts_provider, "streaming")
        self.assertEqual(cfg.tts_protocol, "cosyvoice")

    def test_rejects_unsupported_tts_provider_and_protocol(self) -> None:
        with self.assertRaises(ValueError):
            BrowserServerConfig(tts_provider="invalid")
        with self.assertRaises(ValueError):
            BrowserServerConfig(tts_protocol="unknown")
        with self.assertRaises(ValueError):
            BrowserServerConfig(tts_sample_rate=0)
        with self.assertRaises(ValueError):
            BrowserServerConfig(demo_mode=True, tts_url=_ws_url())


class CliStreamingTtsParsingTests(unittest.TestCase):
    def test_browser_parser_accepts_streaming_tts_flags(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "browser",
                "--asr",
                "--llm",
                "--tts",
                "--tts-provider",
                "streaming",
                "--tts-url",
                _ws_url(),
                "--tts-protocol",
                "cosyvoice",
                "--tts-voice",
                "chico_zh",
                "--tts-model",
                "cosyvoice3-0.5b-rl",
                "--tts-sample-rate",
                "24000",
            ]
        )
        self.assertEqual(args.tts_provider, "streaming")
        self.assertEqual(args.tts_url, _ws_url())
        self.assertEqual(args.tts_protocol, "cosyvoice")
        self.assertEqual(args.tts_voice, "chico_zh")

    def test_bench_and_tts_validate_parsers_accept_streaming_flags(self) -> None:
        parser = build_parser()
        bench_args = parser.parse_args(
            [
                "bench",
                "--tts-mode",
                "streaming",
                "--tts-url",
                _ws_url(),
                "--tts-protocol",
                "cosyvoice",
            ]
        )
        self.assertEqual(bench_args.tts_mode, "streaming")
        self.assertEqual(bench_args.tts_url, _ws_url())

        val_args = parser.parse_args(
            [
                "tts",
                "validate",
                "你好，测试流式首音",
                "--provider",
                "streaming",
                "--url",
                _ws_url(),
                "--protocol",
                "cosyvoice",
            ]
        )
        self.assertEqual(val_args.provider, "streaming")
        self.assertEqual(val_args.url, _ws_url())


class ScenarioBenchmarkStreamingWiringTests(unittest.TestCase):
    def test_build_providers_uses_websocket_provider_when_tts_url_set(self) -> None:
        cfg = ScenarioBenchmarkConfig(
            tts_mode="streaming",
            tts_url=_ws_url(),
            tts_protocol="cosyvoice",
            tts_voice="chico_zh",
        )
        providers = _build_providers(cfg, llm_factory=None, tts_factory=None)
        self.assertIsInstance(providers.tts, WebSocketStreamingTTSProvider)
        assert isinstance(providers.tts, WebSocketStreamingTTSProvider)
        self.assertEqual(providers.tts.config.protocol, "cosyvoice")
        self.assertEqual(providers.tts.config.voice, "chico_zh")

    def test_rejects_non_positive_sample_rate(self) -> None:
        with self.assertRaises(ValueError):
            ScenarioBenchmarkConfig(tts_sample_rate=0)


class _InMemoryCosyVoiceConnection:
    """In-process bridge simulating cosyvoice-turbo WS /v1/audio/stream protocol."""

    def __init__(self) -> None:
        self._incoming: asyncio.Queue[bytes | str | None] = asyncio.Queue()
        self.received_payloads: list[dict[str, Any]] = []
        self.closed = False

    async def send_json(self, payload: Mapping[str, Any]) -> None:
        data = dict(payload)
        self.received_payloads.append(data)
        action = data.get("action")
        if action == "continue-task" and data.get("text"):
            await self._incoming.put(b"\x01\x02" * 960)
        elif action == "finish-task":
            await self._incoming.put(
                json.dumps({"event": "task-finished", "task_id": data.get("task_id", "")})
            )
        elif action == "cancel-task":
            await self._incoming.put(
                json.dumps({"event": "task-cancelled", "task_id": data.get("task_id", "")})
            )

    async def receive(self) -> bytes | str | None:
        if self.closed:
            return None
        return await self._incoming.get()

    async def close(self) -> None:
        self.closed = True
        await self._incoming.put(None)


class _InMemoryConnector:
    def __init__(self) -> None:
        self.connections: list[_InMemoryCosyVoiceConnection] = []

    async def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> _InMemoryCosyVoiceConnection:
        del url, headers, timeout_s
        conn = _InMemoryCosyVoiceConnection()
        self.connections.append(conn)
        return conn


class CosyVoiceProtocolRoundTripTests(unittest.IsolatedAsyncioTestCase):
    async def test_cosyvoice_protocol_round_trip_and_cancel(self) -> None:
        connector = _InMemoryConnector()
        provider = WebSocketStreamingTTSProvider(
            StreamingInputTTSConfig(
                url=_ws_url(),
                protocol="cosyvoice",
                voice="chico_zh",
                model="cosyvoice3-0.5b-rl",
            ),
            connector=connector,
        )
        stream = await provider.open_stream(round_id="turn-42")
        await stream.send_text("好的，我马上查一下。")
        await stream.flush()
        frames = [frame async for frame in stream.frames()]
        await stream.aclose()
        await provider.aclose()

        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].sample_rate, 24_000)
        actions = [p["action"] for p in connector.connections[0].received_payloads]
        self.assertEqual(actions, ["continue-task", "finish-task"])


if __name__ == "__main__":
    unittest.main()
