#!/usr/bin/env python3
"""End-to-end verification for Open Voice Agent `--profile local` offline stack.

Supports two execution modes without ever opening a real microphone:
1. `--mode deterministic` (default): Runs a real loopback aiohttp HTTP + /ws
   VoiceSession against a local OpenAI-compatible SSE mock server, verifying
   `--profile local` config resolution, Turn 1 VAD -> ASR -> LLM -> chunked TTS
   with 4-byte `turn_id` framing, Turn 2 voice barge-in interruption, and JSONL
   telemetry round summaries in under 1 second with zero external daemons.
2. `--mode live`: Runs an unmocked Apple Silicon offline E2E replay through
   SileroVAD -> LocalSherpaAsr -> local Ollama -> LocalMlxTts / LocalKokoroTts
   including real speech-driven barge-in interruption and Peak RSS reporting.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import http.client
import json
import os
import resource
import socket
import struct
import subprocess
import sys
import tempfile
import time
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import aiohttp
import numpy as np
from aiohttp import web

from open_voice_agent import config as config_mod
from open_voice_agent import server as server_mod
from open_voice_agent import session as session_mod
from open_voice_agent.backends import (
    LocalKokoroTts,
    LocalMlxTts,
    _resample_float32_mono,
    discover_models_dir,
)
from open_voice_agent.config import VoiceConfig
from open_voice_agent.hardware import detect_hardware
from open_voice_agent.server import apply_profile, create_app
from open_voice_agent.session import VoiceSession
from open_voice_agent.vad import FRAME_SAMPLES

DEFAULT_QUERY_TEXT = "请问今天天气不错适合散步吗"
DEFAULT_BARGE_TEXT = "等一下先停下来"
DEFAULT_LONG_PROMPT = "请用五句话详细讲解语音对话系统如何同时优化首包延迟和打断灵敏度。"


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(raw / divisor, 2)


def _tone_pcm16(frames: int, *, amp: int = 12_000, freq_hz: float = 440.0) -> bytes:
    t = np.arange(frames * FRAME_SAMPLES, dtype=np.float32)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t / 16_000.0)).astype(np.int16)
    return wave.tobytes()


def _silence_pcm16(frames: int) -> bytes:
    return bytes(frames * FRAME_SAMPLES * 2)


def _pcm24k_to_16k(pcm_24k: bytes) -> bytes:
    arr = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32) / 32768.0
    res = _resample_float32_mono(arr, 24_000, 16_000)
    return np.clip(res * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()


async def _start_mock_sse_server() -> tuple[web.AppRunner, int]:
    """Start a local OpenAI-compatible SSE server emitting deterministic Chinese clauses."""
    app = web.Application()

    async def handle_chat(req: web.Request) -> web.StreamResponse:
        body = await req.json()
        messages = body.get("messages") or []
        last_user = str(messages[-1].get("content", "")) if messages else ""
        if not body.get("stream", True):
            return web.json_response(
                {"choices": [{"message": {"role": "assistant", "content": "好的。"}}]}
            )

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
        )
        await resp.prepare(req)
        deltas = (
            [
                "第一句提示，",
                "语音系统需要把首包分句控制在十四个字以内，",
                "同时保留几帧防抖窗口，",
                "这样才能在播放途中实现毫秒级自然打断。",
            ]
            if "讲解" in last_user or "五句" in last_user
            else ["今天天气晴朗，", "微风舒适，非常适合出门散步。"]
        )
        with contextlib.suppress(aiohttp.ClientConnectionError, ConnectionResetError, asyncio.CancelledError):
            for delta in deltas:
                chunk = json.dumps({"choices": [{"delta": {"content": delta}}]}, ensure_ascii=False)
                await resp.write(f"data: {chunk}\n\n".encode())
                await asyncio.sleep(0.03 if "讲解" in last_user or "五句" in last_user else 0.005)
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        return resp

    app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    port = int(site._server.sockets[0].getsockname()[1])
    return runner, port


class _DetAsr:
    def __init__(self, on_partial: Any = None) -> None:
        self._on_partial = on_partial
        self._bytes = 0

    async def send_audio(self, pcm: bytes) -> None:
        self._bytes += len(pcm)
        if self._bytes >= FRAME_SAMPLES * 2 and self._on_partial is not None:
            await self._on_partial("今天天气怎么样")

    async def finish(self) -> str:
        return "今天天气怎么样，适合散步吗"

    async def reset(self) -> None:
        self._bytes = 0

    async def close(self) -> None:
        return None


class _DetTts:
    sample_rate = 24_000

    async def warmup(self) -> None:
        return None

    async def synthesize_stream(self, task_id: str, text_chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        del task_id
        async for clause in text_chunks:
            if clause.strip():
                yield b"\x10\x00" * 1200  # 50 ms @ 24 kHz PCM16
                await asyncio.sleep(0.05)

    async def close(self) -> None:
        return None


async def run_deterministic_verification(*, models_dir: str = "") -> dict[str, Any]:
    """Run deterministic local profile E2E check over real HTTP + WebSocket loopback."""
    sse_runner, sse_port = await _start_mock_sse_server()
    orig_srv_asr = server_mod.build_asr_backend
    orig_srv_tts = server_mod.build_tts_backend
    orig_sess_asr = session_mod.build_asr_backend
    orig_sess_tts = session_mod.build_tts_backend
    orig_probe_sync = server_mod._probe_services_sync
    orig_resolve_vad = config_mod.resolve_vad_model
    ova_runner: web.AppRunner | None = None

    try:
        config_mod.resolve_vad_model = lambda _models_dir="": ""
        with tempfile.TemporaryDirectory(prefix="ova_det_e2e_") as tmp:
            tmp_root = Path(tmp)
            cfg = VoiceConfig(
                models_dir=models_dir,
                vad_model_path="",
                log_dir=str(tmp_root / "logs"),
                ollama_base_url=f"http://127.0.0.1:{sse_port}/v1",
                enable_tools=False,
                barge_in_grace_ms=40,
                barge_in_frames=2,
                silence_ms=128,
                min_speech_ms=96,
                pre_roll_ms=64,
            )
            resolved_mode = apply_profile(cfg, "local", explicit_ollama_model=False)
            assert resolved_mode.startswith("local-"), f"Expected local-* mode, got {resolved_mode}"
            assert cfg.ollama_model == "qwen3:4b-instruct"

            server_mod._probe_services_sync = lambda _cfg: {
                "remote_asr": False,
                "remote_llm": False,
                "remote_tts": False,
                "ollama": True,
            }
            def _det_asr_factory(_cfg: VoiceConfig, *, mode: str, on_partial: Any = None) -> _DetAsr:
                del _cfg, mode
                return _DetAsr(on_partial)

            def _det_tts_factory(_cfg: VoiceConfig, *, mode: str) -> _DetTts:
                del _cfg, mode
                return _DetTts()

            server_mod.build_asr_backend = _det_asr_factory  # type: ignore[assignment]
            server_mod.build_tts_backend = _det_tts_factory  # type: ignore[assignment]
            session_mod.build_asr_backend = _det_asr_factory  # type: ignore[assignment]
            session_mod.build_tts_backend = _det_tts_factory  # type: ignore[assignment]

            app = create_app(cfg)
            ova_runner = web.AppRunner(app)
            await ova_runner.setup()
            ova_site = web.TCPSite(ova_runner, "127.0.0.1", 0)
            await ova_site.start()
            assert ova_site._server is not None
            ova_port = int(ova_site._server.sockets[0].getsockname()[1])
            base_url = f"http://127.0.0.1:{ova_port}"

            async with aiohttp.ClientSession() as client:
                async with client.get(f"{base_url}/health") as h_resp:
                    assert h_resp.status == 200
                    health = await h_resp.json()
                    assert health["profile"] == "local"
                    assert health["mode"] == resolved_mode
                    assert health["ollama_model"] == "qwen3:4b-instruct"

                async with client.get(f"{base_url}/api/config") as c_resp:
                    assert c_resp.status == 200
                    cfg_payload = await c_resp.json()
                    assert "local" in cfg_payload["supported_profiles"]

                events: list[dict[str, Any]] = []
                audio_headers: list[tuple[int, int]] = []
                turn1_done = asyncio.Event()
                turn2_first_audio = asyncio.Event()
                barge_interrupt = asyncio.Event()
                waiting_for_barge = False

                async with client.ws_connect(f"ws://127.0.0.1:{ova_port}/ws") as ws:
                    async def _reader() -> None:
                        async for msg in ws:
                            if msg.type is aiohttp.WSMsgType.TEXT:
                                data = json.loads(msg.data)
                                events.append(data)
                                etype = data.get("type")
                                if etype == "assistant_done" and data.get("turn_id") == 1:
                                    turn1_done.set()
                                elif etype == "interrupt" and waiting_for_barge:
                                    barge_interrupt.set()
                            elif msg.type is aiohttp.WSMsgType.BINARY:
                                assert len(msg.data) >= 4
                                tid = struct.unpack("<I", msg.data[:4])[0]
                                payload_len = len(msg.data) - 4
                                assert payload_len % 2 == 0
                                audio_headers.append((tid, payload_len))
                                if tid == 2 and payload_len > 0:
                                    turn2_first_audio.set()

                    reader_task = asyncio.create_task(_reader())
                    try:
                        # Turn 1: Binary PCM16 tone -> VAD -> ASR -> Mock SSE LLM -> TTS -> WS binary frames
                        await ws.send_bytes(_tone_pcm16(5) + _silence_pcm16(5))
                        await asyncio.wait_for(turn1_done.wait(), timeout=5.0)

                        # Turn 2: Long response interrupted mid-flight by voice barge-in frames
                        await ws.send_json({"type": "text", "text": DEFAULT_LONG_PROMPT})
                        await asyncio.wait_for(turn2_first_audio.wait(), timeout=5.0)
                        await asyncio.sleep(0.06)  # Clear 40ms grace window
                        waiting_for_barge = True
                        barge_t0 = time.perf_counter()
                        await ws.send_bytes(_tone_pcm16(4))
                        await asyncio.wait_for(barge_interrupt.wait(), timeout=5.0)
                        barge_ms = round((time.perf_counter() - barge_t0) * 1000.0, 2)
                        await asyncio.sleep(0.08)
                    finally:
                        reader_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await reader_task

                async with client.get(f"{base_url}/api/logs/latest") as l_resp:
                    assert l_resp.status == 200
                    logs = await l_resp.json()

            turn1_frames = [p for tid, p in audio_headers if tid == 1]
            turn2_frames = [p for tid, p in audio_headers if tid == 2]
            latency_ev = next((e for e in events if e.get("type") == "latency" and e.get("turn_id") == 1), None)
            assert latency_ev is not None, "Missing Turn 1 latency event"
            assert turn1_frames, "Turn 1 produced no binary audio frames"
            assert turn2_frames, "Turn 2 produced no binary audio frames before barge-in"
            rounds = logs.get("rounds") or []
            assert len(rounds) >= 2, f"Expected >=2 logged rounds, got {rounds}"
            assert rounds[0].get("interrupted") is False
            assert rounds[1].get("interrupted") is True

            return {
                "mode": "deterministic",
                "resolved_mode": resolved_mode,
                "profile": cfg.profile,
                "ollama_model": cfg.ollama_model,
                "turn1": {
                    "frames": len(turn1_frames),
                    "pcm_bytes": sum(turn1_frames),
                    "e2e_ttfa_ms": latency_ev.get("total_ms"),
                },
                "turn2_barge_in": {
                    "triggered": True,
                    "abort_ms": barge_ms,
                    "frames_before_interrupt": len(turn2_frames),
                },
                "telemetry_rounds": len(rounds),
                "peak_rss_mb": _peak_rss_mb(),
            }
    finally:
        config_mod.resolve_vad_model = orig_resolve_vad
        server_mod.build_asr_backend = orig_srv_asr
        server_mod.build_tts_backend = orig_srv_tts
        session_mod.build_asr_backend = orig_sess_asr
        session_mod.build_tts_backend = orig_sess_tts
        server_mod._probe_services_sync = orig_probe_sync
        if ova_runner is not None:
            await ova_runner.cleanup()
        await sse_runner.cleanup()


def _probe_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _ollama_http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    parsed = urlparse(root)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    prefix = parsed.path.rstrip("/")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        raw_body = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if raw_body is not None else {}
        conn.request(method, f"{prefix}{path}", body=raw_body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        if resp.status >= 400:
            raise RuntimeError(f"Ollama HTTP {resp.status}: {raw[:120]}")
        loaded = json.loads(raw) if raw.strip() else {}
        return loaded if isinstance(loaded, dict) else {}
    finally:
        conn.close()


def _wait_ollama_tags(base_url: str, *, timeout_s: float = 20.0) -> list[str]:
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            data = _ollama_http_json(base_url, "GET", "/api/tags", timeout_s=1.5)
            return [str(m.get("name", "")) for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
        except (http.client.HTTPException, OSError, TimeoutError, ValueError, RuntimeError) as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Ollama unavailable at {base_url}: {last_err}")


def _read_wav_pcm16_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16_000:
            raise ValueError(f"Expected 16kHz mono PCM16 WAV: {path}")
        return wf.readframes(wf.getnframes())


def _write_wav_pcm16_16k(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(pcm)


async def _synthesize_probe_16k(text: str, *, mlx_model: str, voice: str) -> bytes:
    """Generate clean offline 16 kHz PCM16LE speech fixture without opening any microphone."""
    synth = LocalMlxTts(mlx_model, voice=voice)
    await synth.warmup()
    chunks: list[bytes] = []

    async def _one() -> AsyncIterator[str]:
        yield text

    async for pcm in synth.synthesize_stream("fixture", _one()):
        chunks.append(pcm)
    await synth.close()
    return _pcm24k_to_16k(b"".join(chunks))


async def _run_live_single(
    *,
    tts_backend: str,
    models_dir: Path,
    ollama_base_url: str,
    ollama_model: str,
    mlx_tts_model: str,
    tts_voice: str,
    query_16k: bytes,
    barge_16k: bytes,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ova_live_e2e_") as tmp:
        tmp_root = Path(tmp)
        target_mode = "local-onnx" if tts_backend == "kokoro" else "local-mlx"
        cfg = VoiceConfig(
            mode=target_mode,
            profile="local",
            models_dir=str(models_dir),
            log_dir=str(tmp_root / "logs"),
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            mlx_tts_model=mlx_tts_model,
            tts_voice=tts_voice if target_mode == "local-mlx" else "kokoro_zh_f1",
            enable_tools=False,
            llm_max_tokens=96,
            barge_in_grace_ms=250,
            barge_in_frames=2,
        )

        # Pre-warm Ollama explicitly so Turn 1 reflects steady-state warm latency (warmup reported separately).
        warm_payload = {
            "model": ollama_model,
            "messages": [{"role": "user", "content": "说好"}],
            "max_tokens": 8,
            "stream": False,
        }
        t_llm_warm0 = time.perf_counter()
        _ollama_http_json(ollama_base_url, "POST", "/v1/chat/completions", body=warm_payload, timeout_s=60.0)
        llm_warmup_ms = round((time.perf_counter() - t_llm_warm0) * 1000.0, 1)

        events: list[dict[str, Any]] = []
        audio_frames: list[tuple[int, float, int]] = []
        done_event = asyncio.Event()
        first_audio_turn2 = asyncio.Event()
        interrupt_event = asyncio.Event()
        active_turn = 1

        async def send_json(payload: dict[str, Any]) -> None:
            payload["_ts"] = time.perf_counter()
            events.append(payload)
            etype = payload.get("type")
            if etype == "assistant_done":
                done_event.set()
            elif etype == "interrupt":
                interrupt_event.set()

        async def send_bytes(data: bytes) -> None:
            assert len(data) >= 4
            tid = struct.unpack("<I", data[:4])[0]
            payload_len = len(data) - 4
            assert payload_len % 2 == 0
            audio_frames.append((tid, time.perf_counter(), payload_len))
            if active_turn == 2 and payload_len > 0:
                first_audio_turn2.set()

        explicit_tts = (
            LocalKokoroTts(models_dir / "kokoro", voice="kokoro_zh_f1")
            if tts_backend == "kokoro"
            else None
        )
        session = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            tts=explicit_tts,
            resolved_mode=target_mode,
        )
        t_sess_warm0 = time.perf_counter()
        await session.start()
        session_start_warmup_ms = round((time.perf_counter() - t_sess_warm0) * 1000.0, 1)

        silence_200ms = b"\x00" * (16_000 * 2 * 200 // 1000)
        silence_960ms = b"\x00" * (16_000 * 2 * 960 // 1000)
        turn1_stream = silence_200ms + query_16k + silence_960ms
        frame_bytes = FRAME_SAMPLES * 2

        for off in range(0, len(turn1_stream), frame_bytes):
            chunk = turn1_stream[off : off + frame_bytes]
            if len(chunk) < frame_bytes:
                chunk = chunk + b"\x00" * (frame_bytes - len(chunk))
            await session.handle_audio(chunk)
            await asyncio.sleep(0.004)
        await asyncio.wait_for(done_event.wait(), timeout=60.0)

        turn1_frames = [f for f in audio_frames if f[0] == 1]
        turn1_pcm_bytes = sum(f[2] for f in turn1_frames)

        # Turn 2: Real audio barge-in during active speaking
        active_turn = 2
        await session.handle_text(DEFAULT_LONG_PROMPT)
        await asyncio.wait_for(first_audio_turn2.wait(), timeout=45.0)
        interrupt_event.clear()
        await asyncio.sleep(0.30)  # Clear 250ms grace period

        pre_barge_count = sum(1 for ev in events if ev.get("type") == "interrupt")
        barge_start = time.perf_counter()
        for off in range(0, len(barge_16k), frame_bytes):
            chunk = barge_16k[off : off + frame_bytes]
            if len(chunk) < frame_bytes:
                chunk = chunk + b"\x00" * (frame_bytes - len(chunk))
            await session.handle_audio(chunk)
            if interrupt_event.is_set():
                break
            await asyncio.sleep(0.005)
        if not interrupt_event.is_set():
            await asyncio.wait_for(interrupt_event.wait(), timeout=15.0)
        post_interrupts = [ev for ev in events if ev.get("type") == "interrupt"]
        assert len(post_interrupts) > pre_barge_count, "Voice barge-in interrupt failed to fire"
        barge_abort_ms = round((post_interrupts[-1]["_ts"] - barge_start) * 1000.0, 1)
        await asyncio.sleep(0.15)

        telem_files = list((tmp_root / "logs").glob("*.jsonl"))
        rows: list[dict[str, Any]] = []
        for tf in telem_files:
            for line in tf.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        summaries = [r for r in rows if r.get("event") == "round_summary"]
        await session.close()
        turn1_summary = summaries[0] if summaries else None
        assert turn1_summary is not None, "Turn 1 produced no round_summary"
        assert turn1_summary.get("status") == "ok", f"Turn 1 failed/interrupted: {turn1_summary}"
        assert turn1_frames, "Turn 1 produced no audio frames"

        return {
            "tts_backend": target_mode,
            "ollama_model": ollama_model,
            "ollama_warmup_ms": llm_warmup_ms,
            "session_start_warmup_ms": session_start_warmup_ms,
            "turn1": {
                "summary": turn1_summary,
                "audio_frames": len(turn1_frames),
                "audio_pcm_bytes": turn1_pcm_bytes,
                "audio_duration_sec": round(turn1_pcm_bytes / 2.0 / 24_000.0, 2),
            },
            "turn2_barge_in": {
                "triggered": True,
                "abort_ms_from_speech_onset": barge_abort_ms,
                "summary": summaries[-1] if len(summaries) > 1 else None,
            },
            "peak_rss_mb": _peak_rss_mb(),
        }


async def run_live_verification(args: argparse.Namespace) -> dict[str, Any]:
    """Run real unmocked local M3 Pro offline E2E verification (zero mic)."""
    models_dir = discover_models_dir(args.models_dir)
    if models_dir is None:
        raise RuntimeError("Local .models directory not found; pass --models-dir")

    ollama_base = args.ollama_base_url or "http://127.0.0.1:11434/v1"
    ollama_proc: subprocess.Popen[bytes] | None = None
    ollama_started = False
    try:
        try:
            installed = _wait_ollama_tags(ollama_base, timeout_s=1.0)
        except Exception:
            if not args.ephemeral_ollama:
                raise
            ollama_proc = subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            ollama_started = True
            installed = _wait_ollama_tags(ollama_base, timeout_s=20.0)

        t_prep0 = time.perf_counter()
        fixture_dir = Path(args.fixture_dir).expanduser() if args.fixture_dir else None
        query_wav = (fixture_dir / "query_16k.wav") if fixture_dir else None
        barge_wav = (fixture_dir / "barge_16k.wav") if fixture_dir else None
        if query_wav is not None and barge_wav is not None and query_wav.exists() and barge_wav.exists():
            query_16k = _read_wav_pcm16_16k(query_wav)
            barge_16k = _read_wav_pcm16_16k(barge_wav)
        else:
            query_16k = await _synthesize_probe_16k(
                DEFAULT_QUERY_TEXT, mlx_model=args.mlx_tts_model, voice=args.tts_voice
            )
            barge_16k = await _synthesize_probe_16k(
                DEFAULT_BARGE_TEXT, mlx_model=args.mlx_tts_model, voice=args.tts_voice
            )
            if query_wav is not None and barge_wav is not None:
                _write_wav_pcm16_16k(query_wav, query_16k)
                _write_wav_pcm16_16k(barge_wav, barge_16k)
        fixture_prep_ms = round((time.perf_counter() - t_prep0) * 1000.0, 1)

        backends_to_run = (
            ["mlx", "kokoro"]
            if args.compare_kokoro
            else [("kokoro" if args.tts_backend == "kokoro" else "mlx")]
        )
        runs: list[dict[str, Any]] = []
        for backend in backends_to_run:
            runs.append(
                await _run_live_single(
                    tts_backend=backend,
                    models_dir=models_dir,
                    ollama_base_url=ollama_base,
                    ollama_model=args.ollama_model,
                    mlx_tts_model=args.mlx_tts_model,
                    tts_voice=args.tts_voice,
                    query_16k=query_16k,
                    barge_16k=barge_16k,
                )
            )

        hw = detect_hardware()
        return {
            "mode": "live",
            "hardware": {"chip": hw.chip, "ram_gb": hw.ram_gb, "tier": hw.tier},
            "installed_ollama_models": installed,
            "ollama_ephemeral_started": ollama_started,
            "fixture_prep_ms": fixture_prep_ms,
            "runs": runs,
        }
    finally:
        if ollama_proc is not None and ollama_proc.poll() is None:
            ollama_proc.terminate()
            try:
                ollama_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ollama_proc.kill()
                ollama_proc.wait(timeout=5)
        if ollama_started:
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline and _probe_port_open("127.0.0.1", 11434):
                time.sleep(0.1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify Open Voice Agent --profile local offline E2E stack.")
    parser.add_argument(
        "--mode",
        choices=("deterministic", "live"),
        default="deterministic",
        help="deterministic = fast CI loopback E2E (default); live = unmocked M3 Pro offline replay",
    )
    parser.add_argument("--models-dir", default="", help="Path to local .models directory")
    parser.add_argument("--ollama-base-url", default="", help="Local Ollama OpenAI-compatible /v1 URL")
    parser.add_argument("--ollama-model", default="qwen3:4b-instruct", help="Ollama model name for live mode")
    parser.add_argument(
        "--mlx-tts-model",
        default="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit",
        help="MLX TTS model repo or local path",
    )
    parser.add_argument("--tts-voice", default="Vivian", help="TTS voice preset")
    parser.add_argument("--tts-backend", choices=("auto", "mlx", "kokoro"), default="auto", help="Live TTS backend")
    parser.add_argument("--compare-kokoro", action="store_true", help="In live mode, run both MLX and Kokoro E2E")
    parser.add_argument("--fixture-dir", default="", help="Optional directory to cache/read 16kHz WAV probes for isolated Peak RSS runs")
    parser.add_argument(
        "--ephemeral-ollama",
        action="store_true",
        help="Auto-start `ollama serve` if down and guarantee termination before exiting",
    )
    parser.add_argument("--json-out", default="", help="Optional output file path for JSON report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    args = parse_args(argv)
    if args.mode == "live":
        payload = asyncio.run(run_live_verification(args))
    else:
        payload = asyncio.run(run_deterministic_verification(models_dir=args.models_dir))

    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.json_out:
        out_path = Path(args.json_out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
