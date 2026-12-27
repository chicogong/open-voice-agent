"""Minimal aiohttp HTTP + WebSocket server for Open Voice Agent v2."""

from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import Awaitable, Callable
from pathlib import Path

import aiohttp
from aiohttp import web

from .config import VoiceConfig
from .session import VoiceSession

WEB_DIR = Path(__file__).parent / "web"
CONFIG_KEY: web.AppKey[VoiceConfig] = web.AppKey("config", VoiceConfig)
HandlerFn = Callable[[web.Request], Awaitable[web.StreamResponse]]


@web.middleware
async def _no_cache_static(request: web.Request, handler: HandlerFn) -> web.StreamResponse:
    resp = await handler(request)
    if request.path == "/" or request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


def create_app(config: VoiceConfig | None = None) -> web.Application:
    cfg = config or VoiceConfig.from_env()
    app = web.Application(middlewares=[_no_cache_static])
    app[CONFIG_KEY] = cfg
    active_sessions: set[VoiceSession] = set()

    async def on_shutdown(_target_app: web.Application) -> None:
        for sess in list(active_sessions):
            with contextlib.suppress(aiohttp.ClientError, OSError, RuntimeError):
                await sess.close()
        active_sessions.clear()

    app.on_shutdown.append(on_shutdown)

    async def handle_index(_request: web.Request) -> web.FileResponse:
        return web.FileResponse(WEB_DIR / "index.html")

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "version": "2.0.0",
                "model": cfg.llm_model,
                "tts_sample_rate": cfg.tts_sample_rate,
                "tts_voice": cfg.tts_voice,
                "persona": cfg.persona,
                "vad_onnx": bool(cfg.vad_model_path and Path(cfg.vad_model_path).exists()),
            }
        )

    async def handle_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024, heartbeat=25.0)
        await ws.prepare(request)

        async def send_json(payload: dict) -> None:
            if not ws.closed:
                with contextlib.suppress(ConnectionResetError, RuntimeError):
                    await ws.send_json(payload)

        async def send_bytes(payload: bytes) -> None:
            if not ws.closed:
                with contextlib.suppress(ConnectionResetError, RuntimeError):
                    await ws.send_bytes(payload)

        session = VoiceSession(cfg, send_json, send_bytes)
        active_sessions.add(session)

        try:
            await session.start()
            async for msg in ws:
                if msg.type is aiohttp.WSMsgType.BINARY:
                    await session.handle_audio(msg.data)
                elif msg.type is aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(data, dict):
                        continue
                    mtype = data.get("type")
                    if mtype == "text":
                        await session.handle_text(str(data.get("text", "")))
                    elif mtype == "interrupt":
                        await session.interrupt()
                    elif mtype == "clear":
                        await session.clear_history()
                    elif mtype == "welcome":
                        await session.handle_welcome()
                    elif mtype == "config":
                        raw_silence = data.get("silence_ms")
                        silence_val = int(raw_silence) if isinstance(raw_silence, (int, float)) else None
                        voice_val = str(data["voice"]) if "voice" in data else None
                        persona_val = str(data["persona"]) if "persona" in data else None
                        await session.update_config(
                            voice=voice_val,
                            persona=persona_val,
                            silence_ms=silence_val,
                        )
                elif msg.type is aiohttp.WSMsgType.ERROR:
                    break
        finally:
            active_sessions.discard(session)
            await session.close()

        return ws

    app.router.add_get("/", handle_index)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/ws", handle_ws)
    app.router.add_static("/static", WEB_DIR, show_index=False)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Open Voice Agent v2 — Minimal Streaming Server")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--silence-ms", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = VoiceConfig.from_env()
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.model:
        cfg.llm_model = args.model
    if args.silence_ms is not None:
        cfg.silence_ms = args.silence_ms

    web.run_app(create_app(cfg), host=cfg.host, port=cfg.port, print=print)
