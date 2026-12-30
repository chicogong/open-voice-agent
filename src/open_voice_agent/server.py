"""Minimal aiohttp HTTP + WebSocket server + Admin Config & AI Optimizer APIs for Open Voice Agent v2."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import aiohttp
from aiohttp import web

from .backends import (
    LOCAL_VOICE_PRESETS,
    build_asr_backend,
    build_llm_backend,
    build_tts_backend,
    inspect_local_models,
    resolve_ollama_model,
)
from .config import (
    DEFAULT_LOCAL_OLLAMA_MODEL,
    PERSONA_PRESETS,
    SUPPORTED_MODES,
    SUPPORTED_PROFILES,
    VOICE_PRESETS,
    VoiceConfig,
)
from .hardware import (
    HardwareProfile,
    detect_hardware,
    format_doctor_report,
    get_process_rss_mb,
    probe_tcp,
    probe_tcp_async,
    resolve_auto_mode,
    resolve_profile_mode,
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


def _service_targets(cfg: VoiceConfig) -> list[tuple[str, str, int]]:
    def _hp(url: str, default_port: int) -> tuple[str, int]:
        p = urlparse(url)
        return p.hostname or "127.0.0.1", p.port or default_port

    return [
        ("remote_asr", *_hp(cfg.asr_url, 18302)),
        ("remote_llm", *_hp(cfg.llm_base_url, 18301)),
        ("remote_tts", *_hp(cfg.tts_url, 18202)),
        ("ollama", *_hp(cfg.ollama_base_url, 11434)),
    ]


def _probe_services_sync(cfg: VoiceConfig) -> dict[str, bool]:
    return {name: probe_tcp(host, port) for name, host, port in _service_targets(cfg)}


async def _probe_services_async(cfg: VoiceConfig) -> dict[str, bool]:
    targets = _service_targets(cfg)
    results = await asyncio.gather(*(probe_tcp_async(h, p) for _, h, p in targets))
    return {name: up for (name, _, _), up in zip(targets, results, strict=True)}


def _resolve_mode(cfg: VoiceConfig, hw: HardwareProfile, ports: dict[str, bool], models: dict[str, Any]) -> str:
    return resolve_auto_mode(
        cfg.mode, hw,
        remote_llm_up=ports["remote_llm"], remote_tts_up=ports["remote_tts"],
        ollama_up=ports["ollama"], local_onnx_ready=bool(models["x_asr"] and models["kokoro"]),
    )


def apply_profile(
    cfg: VoiceConfig,
    profile: str = "",
    *,
    hw: HardwareProfile | None = None,
    local_models: dict[str, Any] | None = None,
    explicit_mode: bool = False,
    explicit_ollama_model: bool | None = None,
) -> str:
    """Apply a user-friendly preset profile (such as `local`) to VoiceConfig."""
    active_profile = (profile or cfg.profile).strip().lower()
    if not active_profile or active_profile == "auto":
        return cfg.mode
    profile_hw = hw or detect_hardware()
    models = local_models if local_models is not None else inspect_local_models(cfg.models_dir)
    local_onnx_ready = bool(models.get("x_asr") and models.get("kokoro"))
    target_mode = resolve_profile_mode(active_profile, profile_hw, local_onnx_ready=local_onnx_ready)
    if active_profile in SUPPORTED_PROFILES:
        cfg.profile = active_profile
    if not explicit_mode:
        cfg.mode = target_mode
    if active_profile == "local" or cfg.mode.startswith("local-"):
        has_env_ollama = (
            cfg.ollama_model_explicit or bool(os.getenv("OVA_OLLAMA_MODEL"))
            if explicit_ollama_model is None
            else explicit_ollama_model
        )
        if not has_env_ollama and cfg.ollama_model == "qwen2.5:7b":
            cfg.ollama_model = DEFAULT_LOCAL_OLLAMA_MODEL
        if cfg.mode == "local-mlx" and not cfg.tts_voice:
            cfg.tts_voice = "Vivian"
    return cfg.mode


def create_app(config: VoiceConfig | None = None) -> web.Application:
    cfg = config or VoiceConfig.from_env()
    cfg.refresh_vad_model()
    hw = detect_hardware()
    ports_init, models_init = _probe_services_sync(cfg), inspect_local_models(cfg.models_dir)
    if cfg.profile:
        apply_profile(cfg, cfg.profile, hw=hw, local_models=models_init, explicit_mode=(cfg.mode != "auto"))
    state: dict[str, Any] = {
        "mode": _resolve_mode(cfg, hw, ports_init, models_init),
        "ports": ports_init,
        "local_models": models_init,
        "latest_session": None,
    }

    app = web.Application(middlewares=[_no_cache_static])
    app[CONFIG_KEY] = cfg
    active_sessions: set[VoiceSession] = set()
    log_dir = Path(cfg.log_dir).expanduser() if cfg.log_dir else None

    async def on_shutdown(_target: web.Application) -> None:
        for sess in list(active_sessions):
            with contextlib.suppress(aiohttp.ClientError, OSError, RuntimeError):
                await sess.close()
        active_sessions.clear()

    app.on_shutdown.append(on_shutdown)

    async def _apply_patch(patch: dict[str, Any], *, persist: bool = False) -> dict[str, Any]:
        if "mode" in patch and str(patch["mode"]) in SUPPORTED_MODES:
            cfg.mode = str(patch["mode"])
            state["ports"] = await _probe_services_async(cfg)
            state["local_models"] = inspect_local_models(cfg.models_dir)
            state["mode"] = _resolve_mode(cfg, hw, state["ports"], state["local_models"])
        if "persona" in patch and str(patch["persona"]) in PERSONA_PRESETS:
            preset = PERSONA_PRESETS[str(patch["persona"])]
            cfg.persona, cfg.system_prompt, cfg.welcome_message = str(patch["persona"]), preset["prompt"], preset["welcome"]
        if "system_prompt" in patch and str(patch["system_prompt"]).strip():
            cfg.system_prompt = str(patch["system_prompt"]).strip()
        if "voice" in patch or "tts_voice" in patch:
            cfg.tts_voice = str(patch.get("voice", patch.get("tts_voice", ""))).strip()
        def _is_num(v: Any) -> bool:
            return isinstance(v, (int, float)) and not isinstance(v, bool)

        if _is_num(patch.get("silence_ms")):
            c = max(160, min(1000, int(patch["silence_ms"])))
            cfg.silence_ms, cfg.fast_silence_ms, cfg.hold_silence_ms = c, max(160, c - 100), min(700, c + 180)
        if _is_num(patch.get("vad_threshold")):
            cfg.vad_threshold = round(max(0.25, min(0.9, float(patch["vad_threshold"]))), 2)
        if _is_num(patch.get("barge_in_frames")):
            cfg.barge_in_frames = max(1, min(6, int(patch["barge_in_frames"])))
        if _is_num(patch.get("playback_speed")):
            cfg.playback_speed = round(max(0.8, min(1.6, float(patch["playback_speed"]))), 2)
        if "enable_tools" in patch:
            cfg.enable_tools = bool(patch["enable_tools"])

        for sess in list(active_sessions):
            await sess.update_config(
                mode=state["mode"], voice=cfg.tts_voice, persona=cfg.persona, silence_ms=cfg.silence_ms,
                vad_threshold=cfg.vad_threshold, barge_in_frames=cfg.barge_in_frames,
                enable_tools=cfg.enable_tools, system_prompt=cfg.system_prompt, playback_speed=cfg.playback_speed,
            )
        return {"config": cfg.to_public_dict(), "active_mode": state["mode"], "saved_path": str(cfg.save_user_config()) if persist else ""}

    async def handle_index(_req: web.Request) -> web.FileResponse:
        return web.FileResponse(WEB_DIR / "index.html")

    async def handle_favicon(_req: web.Request) -> web.Response:
        svg = '<svg xmlns="http' + '://www.w3.org/2000/svg" viewBox="0 0 32 32"><circle cx="16" cy="16" r="14" fill="#38bdf8"/><circle cx="16" cy="16" r="6" fill="#0f172a"/></svg>'
        return web.Response(text=svg, content_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    async def handle_health(_req: web.Request) -> web.Response:
        latest: VoiceSession | None = state.get("latest_session")
        return web.json_response({
            "status": "ok", "version": "2.0.0", "mode": state["mode"], "requested_mode": cfg.mode,
            "profile": cfg.profile,
            "tier": hw.tier, "chip": hw.chip, "ram_gb": hw.ram_gb, "rss_mb": get_process_rss_mb(),
            "model": cfg.active_model(state["mode"]),
            "ollama_model": cfg.ollama_model, "mlx_tts_model": cfg.mlx_tts_model,
            "tts_sample_rate": cfg.tts_sample_rate, "tts_voice": cfg.tts_voice,
            "persona": cfg.persona, "enable_tools": cfg.enable_tools,
            "vad_onnx": bool(cfg.vad_model_path and Path(cfg.vad_model_path).exists()),
            "local_models": state["local_models"], "active_task_id": latest.task_id if latest else "",
            "warmed": bool(state.get("warmed", False)),
        })

    async def handle_hardware(_req: web.Request) -> web.Response:
        state["ports"] = await _probe_services_async(cfg)
        state["local_models"] = inspect_local_models(cfg.models_dir)
        return web.json_response({
            "hardware": hw.to_dict(), "active_mode": state["mode"], "requested_mode": cfg.mode,
            "supported_modes": list(SUPPORTED_MODES), "rss_mb": get_process_rss_mb(),
            "ports": state["ports"], "local_models": state["local_models"],
        })

    async def handle_get_config(_req: web.Request) -> web.Response:
        return web.json_response({
            "config": cfg.to_public_dict(), "active_mode": state["mode"],
            "supported_modes": list(SUPPORTED_MODES),
            "supported_profiles": list(SUPPORTED_PROFILES),
            "voices": LOCAL_VOICE_PRESETS if str(state["mode"]) in {"local-onnx", "local-mlx"} else VOICE_PRESETS,
            "personas": [{"id": pid, "label": info["label"]} for pid, info in PERSONA_PRESETS.items()],
        })

    async def handle_post_config(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "invalid json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "json object required"}, status=400)
        return web.json_response(await _apply_patch(body, persist=bool(body.get("persist", False))))

    async def handle_ai_optimize(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except json.JSONDecodeError:
            body = {}
        goal = str(body.get("goal", "")) if isinstance(body, dict) else ""
        apply_now = bool(body.get("apply", True)) if isinstance(body, dict) else True
        latest: VoiceSession | None = state.get("latest_session")
        plan = optimize_config(
            goal, config=cfg, hw=hw,
            telemetry_snapshot=latest.telemetry.get_snapshot() if latest else None,
            local_models=state["local_models"], ports=state["ports"],
        )
        applied = None
        if apply_now and plan["patch"]:
            applied = await _apply_patch(plan["patch"])
            if latest:
                latest.telemetry.log_event("ai_optimize", preset=plan["preset"], goal=plan["goal"], patch=plan["patch"])
        return web.json_response({**plan, "applied": applied})

    async def handle_latest_logs(req: web.Request) -> web.Response:
        try:
            limit = max(1, min(500, int(req.query.get("limit", "60"))))
        except ValueError:
            limit = 60
        latest: VoiceSession | None = state.get("latest_session")
        if latest:
            return web.json_response({**latest.telemetry.get_snapshot(), "events": load_latest_log(log_dir, limit=limit).get("events", [])})
        return web.json_response(load_latest_log(log_dir, limit=limit))

    async def handle_list_logs(_req: web.Request) -> web.Response:
        return web.json_response({"logs": list_session_logs(log_dir)})

    async def handle_ws(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024, heartbeat=25.0)
        await ws.prepare(req)

        async def send_json(payload: dict[str, Any]) -> None:
            if not ws.closed:
                with contextlib.suppress(ConnectionResetError, RuntimeError):
                    await ws.send_json(payload)

        async def send_bytes(payload: bytes) -> None:
            if not ws.closed:
                with contextlib.suppress(ConnectionResetError, RuntimeError):
                    await ws.send_bytes(payload)

        session = VoiceSession(cfg, send_json, send_bytes, hw_profile=hw, resolved_mode=state["mode"])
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
                    t = data.get("type")
                    if t == "text":
                        await session.handle_text(str(data.get("text", "")))
                    elif t == "interrupt":
                        await session.interrupt(reason="ui_button")
                    elif t == "clear":
                        await session.clear_history()
                    elif t == "welcome":
                        await session.handle_welcome()
                    elif t == "playback_start":
                        raw_rid = data.get("round_id", data.get("turn_id", session.turn_id))
                        raw_idx = data.get("text_idx", 0)
                        raw_ms = data.get("playback_start_ms")
                        await session.handle_playback_start(
                            int(raw_rid) if isinstance(raw_rid, (int, float)) else session.turn_id,
                            text_idx=int(raw_idx) if isinstance(raw_idx, (int, float)) else 0,
                            client_offset_ms=float(raw_ms) if isinstance(raw_ms, (int, float)) else None,
                        )
                    elif t == "config":
                        await session.update_config(
                            voice=str(data["voice"]) if "voice" in data else None,
                            persona=str(data["persona"]) if "persona" in data else None,
                            silence_ms=int(data["silence_ms"]) if isinstance(data.get("silence_ms"), (int, float)) else None,
                            vad_threshold=float(data["vad_threshold"]) if isinstance(data.get("vad_threshold"), (int, float)) else None,
                            barge_in_frames=int(data["barge_in_frames"]) if isinstance(data.get("barge_in_frames"), (int, float)) else None,
                            enable_tools=bool(data["enable_tools"]) if "enable_tools" in data else None,
                            playback_speed=float(data["playback_speed"]) if isinstance(data.get("playback_speed"), (int, float)) else None,
                        )
                elif msg.type is aiohttp.WSMsgType.ERROR:
                    break
        finally:
            active_sessions.discard(session)
            await session.close()
        return ws

    for method, path, fn in [
        ("GET", "/", handle_index), ("GET", "/favicon.ico", handle_favicon), ("GET", "/health", handle_health),
        ("GET", "/api/hardware", handle_hardware), ("GET", "/api/config", handle_get_config),
        ("POST", "/api/config", handle_post_config), ("POST", "/api/ai-optimize", handle_ai_optimize),
        ("GET", "/api/logs/latest", handle_latest_logs), ("GET", "/api/logs", handle_list_logs),
        ("GET", "/ws", handle_ws),
    ]:
        app.router.add_route(method, path, fn)
    app.router.add_static("/static", WEB_DIR, show_index=False)

    async def _prewarm_local_stack() -> None:
        mode_now = str(state.get("mode", ""))
        if not mode_now.startswith("local-"):
            state["warmed"] = True
            return
        tasks: list[asyncio.Task[Any]] = []
        asr_obj: Any = None
        tts_obj: Any = None
        llm_obj: Any = None
        try:
            if state["ports"].get("ollama"):
                resolved_om = await resolve_ollama_model(cfg.ollama_base_url, cfg.ollama_model)
                if cfg.ollama_model_explicit and resolved_om != cfg.ollama_model:
                    print(f"[Open Voice Agent v2] Warning: requested local model '{cfg.ollama_model}' not found in Ollama; falling back to '{resolved_om}'")
                cfg.ollama_model = resolved_om
            if mode_now in {"local-onnx", "local-mlx"} and state["local_models"].get("x_asr"):
                asr_obj = build_asr_backend(cfg, mode=mode_now, on_partial=None)
                if callable(asr_warm := getattr(asr_obj, "warmup", None)):
                    tasks.append(asyncio.create_task(asr_warm()))
            if (mode_now == "local-onnx" and state["local_models"].get("kokoro")) or (
                mode_now == "local-mlx" and (hw.runtimes.get("mlx_audio") or state["local_models"].get("kokoro"))
            ):
                tts_obj = build_tts_backend(cfg, mode=mode_now)
                if callable(tts_warm := getattr(tts_obj, "warmup", None)):
                    tasks.append(asyncio.create_task(tts_warm()))
            llm_obj = build_llm_backend(cfg, mode=mode_now)
            if callable(llm_warm := getattr(llm_obj, "warmup", None)):
                tasks.append(asyncio.create_task(llm_warm()))
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            state["warmed"] = True
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            raise
        finally:
            for obj in (asr_obj, llm_obj, tts_obj):
                if obj is not None and callable(getattr(obj, "close", None)):
                    with contextlib.suppress(Exception):
                        await obj.close()

    async def _on_startup(_app: web.Application) -> None:
        state["startup_warmup_task"] = asyncio.create_task(_prewarm_local_stack())

    async def _on_cleanup(_app: web.Application) -> None:
        task: asyncio.Task[Any] | None = state.get("startup_warmup_task")
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Open Voice Agent v2 — Adaptive Multi-Mode Voice Studio")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--profile", choices=SUPPORTED_PROFILES, default=None, help="Preset profile (e.g. `local` for pure offline Apple Silicon MLX/ONNX)")
    p.add_argument("--model", default=None)
    p.add_argument("--mode", choices=SUPPORTED_MODES, default=None)
    p.add_argument("--silence-ms", type=int, default=None)
    p.add_argument("--models-dir", default=None)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--no-tools", action="store_true")
    p.add_argument("--doctor", action="store_true")
    args = p.parse_args(argv)

    cfg = VoiceConfig.from_env()
    for attr in ("host", "port", "silence_ms", "models_dir", "log_dir"):
        if (val := getattr(args, attr)) is not None:
            setattr(cfg, attr, val)
    if args.model:
        cfg.llm_model = args.model
        cfg.ollama_model = args.model
        cfg.ollama_model_explicit = True
    if args.no_tools:
        cfg.enable_tools = False
    cfg.refresh_vad_model()

    hw = detect_hardware()
    models = inspect_local_models(cfg.models_dir)
    if args.profile or cfg.profile:
        apply_profile(cfg, args.profile or cfg.profile, hw=hw, local_models=models, explicit_mode=args.mode is not None)
    if args.mode is not None:
        cfg.mode = args.mode
    ports = _probe_services_sync(cfg)
    mode = _resolve_mode(cfg, hw, ports, models)
    if args.doctor:
        print(format_doctor_report(hw, active_mode=mode, ports=ports, ollama_model=cfg.ollama_model))
        print(f"  Profile    : {cfg.profile or 'default'} | Ollama={cfg.ollama_model} | MLX TTS={cfg.mlx_tts_model}")
        print(f"  Local ONNX : dir={models['models_dir'] or 'none'} vad={models['silero_vad']} x_asr={models['x_asr']} kokoro={models['kokoro']}")
        return

    print(f"[Open Voice Agent v2] {hw.chip} ({hw.ram_gb}GB · {hw.tier.upper()}) | profile={cfg.profile or 'default'} | mode={mode} | vad_onnx={bool(cfg.vad_model_path)} | tools={'on' if cfg.enable_tools else 'off'} | rss={get_process_rss_mb()}MB")
    web.run_app(create_app(cfg), host=cfg.host, port=cfg.port, print=print)
