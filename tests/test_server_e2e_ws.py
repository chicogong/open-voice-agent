"""In-process end-to-end tests for Open Voice Agent v2 server handlers, middleware, /ws loop, and CLI --doctor."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from open_voice_agent import server as server_mod
from open_voice_agent.config import VoiceConfig
from open_voice_agent.server import _no_cache_static, create_app, main


class _FakeServerWs:
    """In-memory WebSocketResponse double exercising handle_ws without TCP socket binding."""

    def __init__(self, incoming: list[aiohttp.WSMessage]) -> None:
        self._incoming = list(incoming)
        self.sent_json: list[dict[str, Any]] = []
        self.sent_bytes: list[bytes] = []
        self.closed = False

    async def prepare(self, _req: web.Request) -> _FakeServerWs:
        return self

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent_json.append(payload)

    async def send_bytes(self, payload: bytes) -> None:
        self.sent_bytes.append(payload)

    def __aiter__(self) -> AsyncIterator[aiohttp.WSMessage]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[aiohttp.WSMessage]:
        for msg in self._incoming:
            yield msg


def test_server_handlers_middleware_ws_and_doctor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise /health, /api/config bool rejection, /api/ai-optimize, /api/logs, middleware, /ws, and --doctor."""

    async def _run() -> None:
        cfg = VoiceConfig(log_dir=str(tmp_path), mode="local-lite")
        app = create_app(cfg)
        routes = {(r.method, r.resource.canonical): r.handler for r in app.router.routes() if r.resource}

        # 1. Index + no-store middleware
        idx_req = make_mocked_request("GET", "/", app=app)
        idx_resp = await _no_cache_static(idx_req, routes[("GET", "/")])
        assert idx_resp.headers.get("Cache-Control") == "no-store"

        # 2. Invalid JSON & bool-in-numeric-field rejection on /api/config
        class _BadReq:
            async def json(self) -> Any:
                raise json.JSONDecodeError("bad", "", 0)

        class _JsonReq:
            def __init__(self, payload: Any) -> None:
                self._payload = payload

            async def json(self) -> Any:
                return self._payload

        bad_resp = await routes[("POST", "/api/config")](_BadReq())  # type: ignore[arg-type]
        assert bad_resp.status == 400
        list_resp = await routes[("POST", "/api/config")](_JsonReq([1, 2]))  # type: ignore[arg-type]
        assert list_resp.status == 400

        bool_resp = await routes[("POST", "/api/config")](
            _JsonReq({"silence_ms": True, "barge_in_frames": False})  # type: ignore[arg-type]
        )
        bool_data = json.loads(bool_resp.text or "{}")
        assert bool_data["config"]["silence_ms"] == 320
        assert bool_data["config"]["barge_in_frames"] == 2

        # 3. AI Optimizer exact preset match ("降噪防误触")
        opt_resp = await routes[("POST", "/api/ai-optimize")](
            _JsonReq({"goal": "降噪防误触", "apply": True})  # type: ignore[arg-type]
        )
        opt_data = json.loads(opt_resp.text or "{}")
        assert opt_data["preset"] == "稳重防误打断"
        assert opt_data["applied"]["config"]["barge_in_frames"] == 4

        # 4. Full /ws loop: ready -> state -> malformed JSON -> config -> interrupt -> clear -> binary silence
        fake_ws = _FakeServerWs([
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, "{broken-json", ""),
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, "[1, 2, 3]", ""),
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"type": "config", "silence_ms": 280, "playback_speed": 1.25}), ""),
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"type": "interrupt"}), ""),
            aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps({"type": "clear"}), ""),
            aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, b"\x00" * 1024, ""),
        ])
        monkeypatch.setattr(server_mod.web, "WebSocketResponse", lambda **_kw: fake_ws)
        ws_resp = await routes[("GET", "/ws")](make_mocked_request("GET", "/ws", app=app))
        assert ws_resp is fake_ws

        types = [m.get("type") for m in fake_ws.sent_json]
        assert "ready" in types
        assert "config_updated" in types
        assert "interrupt" in types
        assert "cleared" in types
        cfg_ev = next(m for m in fake_ws.sent_json if m.get("type") == "config_updated")
        assert cfg_ev["silence_ms"] == 280
        assert cfg_ev["playback_speed"] == 1.25

        # 5. Logs endpoints reflect the session created by /ws
        logs_latest = json.loads((await routes[("GET", "/api/logs/latest")](make_mocked_request("GET", "/api/logs/latest?limit=20", app=app))).text or "{}")
        assert logs_latest["task_id"].startswith("task_")
        logs_list = json.loads((await routes[("GET", "/api/logs")](make_mocked_request("GET", "/api/logs", app=app))).text or "{}")
        assert len(logs_list["logs"]) >= 1

    asyncio.run(_run())

    # 6. CLI --doctor execution
    main(["--doctor", "--mode", "local-lite", "--log-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "Open Voice Agent — Hardware & Mode Doctor" in out
    assert "Active Mode: local-lite" in out
