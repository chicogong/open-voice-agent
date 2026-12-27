"""Minimal aiohttp HTTP + WebSocket server + Admin Config & AI Optimizer APIs for Open Voice Agent v2."""

from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import aiohttp
from aiohttp import web

from .backends import inspect_local_models
from .config import PERSONA_PRESETS, SUPPORTED_MODES, VOICE_PRESETS, VoiceConfig
from .hardware import (
    HardwareProfile,
    detect_hardware,
    format_doctor_report,
    get_process_rss_mb,
    probe_tcp,
    resolve_auto_mode,
)
from .optimizer import optimize_config
from .session import VoiceSession
from .telemetry import list_session_logs, load_latest_log

WEB_DIR = Path(__file__).parent / "web"
CONFIG_KEY: web.AppKey[VoiceConfig] = web.AppKey("config", VoiceConfig)
HandlerFn = Callable[[web.Request], Awaitable[web.StreamResponse]]


@web.middleware
async def _no_cache_static(request: web.Request, handler: HandlerFn) -> web.StreamResponse:
    resp = await handler(request)
    if request.path == "/" or request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


def _probe_services(cfg: VoiceConfig) -> dict[str, bool]:
    def _check(url: str, default_port: int) -> bool:
        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or default_port
        return probe_tcp(host, port)

    return {
        "remote_asr": _check(cfg.asr_url, 18302),
        "remote_llm": _check(cfg.llm_base_url, 18301),
        "remote_tts": _check(cfg.tts_url, 18202),
        "ollama": probe_tcp("127.0.0.1", 11434),
    }


def _resolve_runtime(cfg: VoiceConfig, hw: HardwareProfile) -> tuple[str, dict[str, bool], dict[str, Any]]:
    ports = _probe_services(cfg)
    models = inspect_local_models(cfg.models_dir)
    active_mode = resolve_auto_mode(
        cfg.mode,
        hw,
        remote_llm_up=ports["remote_llm"],
        remote_tts_up=ports["remote_tts"],
        ollama_up=ports["ollama"],
        local_onnx_ready=bool(models["x_asr"] and models["kokoro"]),
    )
    return active_mode, ports, models


def create_app(config: VoiceConfig | None = None) -> web.Application:
    cfg = config or VoiceConfig.from_env()
    hw = detect_hardware()
    active_mode, initial_ports, local_models = _resolve_runtime(cfg, hw)
    state: dict[str, Any] = {
        "mode": active_mode,
        "ports": initial_ports,
        "local_models": local_models,
        "latest_session": None,
    }

    app = web.Application(middlewares=[_no_cache_static])
    app[CONFIG_KEY] = cfg
    active_sessions: set[VoiceSession] = set()
    log_dir = Path(cfg.log_dir).expanduser() if cfg.log_dir else None

    async def on_shutdown(_target_app: web.Application) -> None:
        for sess in list(active_sessions):
            with contextlib.suppress(aiohttp.ClientError, OSError, RuntimeError):
                await sess.close()
        active_sessions.clear()

    app.on_shutdown.append(on_shutdown)

    async def _apply_config_patch(patch: dict[str, Any], *, persist: bool = False) -> dict[str, Any]:
        if "mode" in patch and str(patch["mode"]) in SUPPORTED_MODES:
            cfg.mode = str(patch["mode"])
            resolved, ports, models = _resolve_runtime(cfg, hw)
            state["mode"] = resolved
            state["ports"] = ports
            state["local_models"] = models
        if "persona" in patch and str(patch["persona"]) in PERSONA_PRESETS:
            preset = PERSONA_PRESETS[str(patch["persona"])]
            cfg.persona = str(patch["persona"])
            cfg.system_prompt = preset["prompt"]
            cfg.welcome_message = preset["welcome"]
        if "system_prompt" in patch and str(patch["system_prompt"]).strip():
            cfg.system_prompt = str(patch["system_prompt"]).strip()
        if "voice" in patch or "tts_voice" in patch:
            cfg.tts_voice = str(patch.get("voice", patch.get("tts_voice", ""))).strip()
        if "silence_ms" in patch and isinstance(patch["silence_ms"], (int, float)):
            clamped = max(160, min(1000, int(patch["silence_ms"])))
            cfg.silence_ms = clamped
            cfg.fast_silence_ms = max(160, clamped - 100)
            cfg.hold_silence_ms = min(700, clamped + 180)
        if "vad_threshold" in patch and isinstance(patch["vad_threshold"], (int, float)):
            cfg.vad_threshold = round(max(0.25, min(0.9, float(patch["vad_threshold"]))), 2)
        if "barge_in_frames" in patch and isinstance(patch["barge_in_frames"], (int, float)):
            cfg.barge_in_frames = max(1, min(6, int(patch["barge_in_frames"])))
        if "playback_speed" in patch and isinstance(patch["playback_speed"], (int, float)):
            cfg.playback_speed = round(max(0.8, min(1.6, float(patch["playback_speed"]))), 2)
        if "enable_tools" in patch:
            cfg.enable_tools = bool(patch["enable_tools"])

        for sess in list(active_sessions):
            await sess.update_config(
                voice=cfg.tts_voice,
                persona=cfg.persona,
                silence_ms=cfg.silence_ms,
                vad_threshold=cfg.vad_threshold,
                barge_in_frames=cfg.barge_in_frames,
                enable_tools=cfg.enable_tools,
                system_prompt=cfg.system_prompt,
                playback_speed=cfg.playback_speed,
            )

        saved_path = str(cfg.save_user_config()) if persist else ""
        return {"config": cfg.to_public_dict(), "active_mode": state["mode"], "saved_path": saved_path}

    async def handle_index(_request: web.Request) -> web.FileResponse:
        return web.FileResponse(WEB_DIR / "index.html")

    async def handle_health(_request: web.Request) -> web.Response:
        latest_sess: VoiceSession | None = state.get("latest_session")
        return web.json_response(
            {
                "status": "ok",
                "version": "2.0.0",
                "mode": state["mode"],
                "requested_mode": cfg.mode,
                "tier": hw.tier,
                "chip": hw.chip,
                "ram_gb": hw.ram_gb,
                "rss_mb": get_process_rss_mb(),
                "model": cfg.llm_model,
                "tts_sample_rate": cfg.tts_sample_rate,
                "tts_voice": cfg.tts_voice,
                "persona": cfg.persona,
                "enable_tools": cfg.enable_tools,
                "vad_onnx": bool(cfg.vad_model_path and Path(cfg.vad_model_path).exists()),
                "local_models": state["local_models"],
                "active_task_id": latest_sess.task_id if latest_sess is not None else "",
            }
        )

    async def handle_hardware(_request: web.Request) -> web.Response:
        ports = _probe_services(cfg)
        models = inspect_local_models(cfg.models_dir)
        state["ports"] = ports
        state["local_models"] = models
        return web.json_response(
            {
                "hardware": hw.to_dict(),
                "active_mode": state["mode"],
                "requested_mode": cfg.mode,
                "supported_modes": list(SUPPORTED_MODES),
                "rss_mb": get_process_rss_mb(),
                "ports": ports,
                "local_models": models,
            }
        )

    async def handle_get_config(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "config": cfg.to_public_dict(),
                "active_mode": state["mode"],
                "supported_modes": list(SUPPORTED_MODES),
                "personas": [
                    {"id": pid, "label": info["label"]} for pid, info in PERSONA_PRESETS.items()
                ],
                "voices": VOICE_PRESETS,
            }
        )

    async def handle_post_config(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "invalid json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "json object required"}, status=400)
        persist = bool(body.get("persist", False))
        result = await _apply_config_patch(body, persist=persist)
        return web.json_response(result)

    async def handle_ai_optimize(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except json.JSONDecodeError:
            body = {}
        goal = str(body.get("goal", "")) if isinstance(body, dict) else ""
        apply_now = bool(body.get("apply", True)) if isinstance(body, dict) else True

        latest_sess: VoiceSession | None = state.get("latest_session")
        snap = latest_sess.telemetry.get_snapshot() if latest_sess is not None else None
        plan = optimize_config(
            goal,
            config=cfg,
            hw=hw,
            telemetry_snapshot=snap,
            local_models=state["local_models"],
            ports=state["ports"],
        )
        applied = None
        if apply_now and plan["patch"]:
            applied = await _apply_config_patch(plan["patch"], persist=False)
            if latest_sess is not None:
                latest_sess.telemetry.log_event(
                    "ai_optimize",
                    preset=plan["preset"],
                    goal=plan["goal"],
                    patch=plan["patch"],
                )
        return web.json_response({**plan, "applied": applied})

    async def handle_latest_logs(request: web.Request) -> web.Response:
        limit = int(request.query.get("limit", "60"))
        latest_sess: VoiceSession | None = state.get("latest_session")
        if latest_sess is not None:
            snap = latest_sess.telemetry.get_snapshot()
            disk = load_latest_log(log_dir, limit=limit)
            return web.json_response({**snap, "events": disk.get("events", [])})
        return web.json_response(load_latest_log(log_dir, limit=limit))

    async def handle_list_logs(_request: web.Request) -> web.Response:
        return web.json_response({"logs": list_session_logs(log_dir)})

    async def handle_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024, heartbeat=25.0)
        await ws.prepare(request)

        async def send_json(payload: dict[str, Any]) -> None:
            if not ws.closed:
                with contextlib.suppress(ConnectionResetError, RuntimeError):
                    await ws.send_json(payload)

        async def send_bytes(payload: bytes) -> None:
            if not ws.closed:
                with contextlib.suppress(ConnectionResetError, RuntimeError):
                    await ws.send_bytes(payload)

        session = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            hw_profile=hw,
            resolved_mode=state["mode"],
        )
        active_sessions.add(session)
        state["latest_session"] = session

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
                        await session.interrupt(reason="ui_button")
                    elif mtype == "clear":
                        await session.clear_history()
                    elif mtype == "welcome":
                        await session.handle_welcome()
                    elif mtype == "config":
                        raw_silence = data.get("silence_ms")
                        raw_vad = data.get("vad_threshold")
                        raw_barge = data.get("barge_in_frames")
                        raw_speed = data.get("playback_speed")
                        await session.update_config(
                            voice=str(data["voice"]) if "voice" in data else None,
                            persona=str(data["persona"]) if "persona" in data else None,
                            silence_ms=int(raw_silence) if isinstance(raw_silence, (int, float)) else None,
                            vad_threshold=float(raw_vad) if isinstance(raw_vad, (int, float)) else None,
                            barge_in_frames=int(raw_barge) if isinstance(raw_barge, (int, float)) else None,
                            enable_tools=bool(data["enable_tools"]) if "enable_tools" in data else None,
                            playback_speed=float(raw_speed) if isinstance(raw_speed, (int, float)) else None,
                        )
                elif msg.type is aiohttp.WSMsgType.ERROR:
                    break
        finally:
            active_sessions.discard(session)
            await session.close()

        return ws

    app.router.add_get("/", handle_index)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/api/hardware", handle_hardware)
    app.router.add_get("/api/config", handle_get_config)
    app.router.add_post("/api/config", handle_post_config)
    app.router.add_post("/api/ai-optimize", handle_ai_optimize)
    app.router.add_get("/api/logs/latest", handle_latest_logs)
    app.router.add_get("/api/logs", handle_list_logs)
    app.router.add_get("/ws", handle_ws)
    app.router.add_static("/static", WEB_DIR, show_index=False)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Open Voice Agent v2 — Adaptive Multi-Mode Voice Studio")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--mode", choices=SUPPORTED_MODES, default=None)
    parser.add_argument("--silence-ms", type=int, default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--doctor", action="store_true", help="Print hardware & readiness diagnostics and exit")
    args = parser.parse_args(argv)

    cfg = VoiceConfig.from_env()
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.model:
        cfg.llm_model = args.model
    if args.mode:
        cfg.mode = args.mode
    if args.silence_ms is not None:
        cfg.silence_ms = args.silence_ms
    if args.models_dir:
        cfg.models_dir = args.models_dir
    if args.log_dir:
        cfg.log_dir = args.log_dir
    if args.no_tools:
        cfg.enable_tools = False

    hw = detect_hardware()
    active_mode, ports, models = _resolve_runtime(cfg, hw)
    if args.doctor:
        print(format_doctor_report(hw, active_mode=active_mode, ports=ports))
        print(
            "  Local ONNX    : "
            + f"dir={models['models_dir'] or 'none'} "
            + f"vad={models['silero_vad']} x_asr={models['x_asr']} kokoro={models['kokoro']}"
        )
        return

    print(
        f"[Open Voice Agent v2] {hw.chip} ({hw.ram_gb}GB · {hw.tier.upper()}) | "
        f"mode={active_mode} | tools={'on' if cfg.enable_tools else 'off'} | "
        f"rss={get_process_rss_mb()}MB"
    )
    web.run_app(create_app(cfg), host=cfg.host, port=cfg.port, print=print)
