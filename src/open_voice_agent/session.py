"""Minimal, high-speed streaming voice session: VAD -> ASR -> LLM (+Tools) -> TTS + Task/Round Telemetry."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import struct
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import aiohttp

from .asr import HintProvider, resolve_asr_context_hints
from .backends import LOCAL_VOICE_PRESETS, build_asr_backend, build_llm_backend, build_tts_backend
from .config import PERSONA_PRESETS, VOICE_PRESETS, VoiceConfig
from .hardware import HardwareProfile, detect_hardware, get_process_rss_mb
from .llm import LlmChunk, SentenceChunker
from .telemetry import SessionTelemetry
from .tools import AssistantToolbox, format_local_datetime
from .vad import FRAME_MS, SileroVad

logger = logging.getLogger(__name__)
_UPSTREAM_ERRORS = (aiohttp.ClientError, OSError, TimeoutError, RuntimeError, ValueError)
SessionState = Literal["idle", "listening", "thinking", "speaking"]
SendJsonFn = Callable[[dict[str, Any]], Awaitable[None]]
SendBytesFn = Callable[[bytes], Awaitable[None]]

_TERMINAL_PUNCT = frozenset("。！？.!?")
_CONTINUATION_SUFFIXES = ("，", "、", ",", ";", ":", "就是", "然后", "但是", "因为", "如果", "所以", "那个", "还有", "不过", "而且", "或者", "比方说", "也就是说", "首先", "第一", " and", " but", " so", " because", " or", " well", " like", " wait")
_PUNCT_STRIP_RE = re.compile(r"[\s，。！？；：、,.!?;:~～…—\-]+")
_FILLER_NOISE = frozenset({"嗯", "啊", "哦", "呃", "哎", "呵", "哈", "额", "唔", "唉", "诶", "呀", "um", "uh", "hmm", "hm", "ah", "eh"})


SvadChecker = Callable[[str], Awaitable[bool]]
_FIRST_SENTENCE_SPLIT_RE = re.compile(r"[。！？.!?\n]+")
_CONTEXT_SKIP_MARKERS = ("未启动", "未连通", "失败", "没听清", "再说一遍", "抱歉", "error")


def is_noise_utterance(text: str) -> bool:
    core = _PUNCT_STRIP_RE.sub("", text).lower()
    return not core or core in _FILLER_NOISE


def extract_recent_context_sentences(
    history: list[dict[str, str]],
    *,
    max_sentences: int = 3,
    max_chars: int = 120,
) -> list[str]:
    """Extract first sentences of recent valid assistant replies for ASR contextual biasing."""
    collected: list[str] = []
    seen: set[str] = set()
    for msg in reversed(history):
        if msg.get("role") != "assistant":
            continue
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        lower = content.lower()
        if any(marker in lower for marker in _CONTEXT_SKIP_MARKERS):
            continue
        first = _FIRST_SENTENCE_SPLIT_RE.split(content, maxsplit=1)[0].strip()
        if not first:
            continue
        first = first[:max_chars]
        if first not in seen:
            seen.add(first)
            collected.append(first)
            if len(collected) >= max_sentences:
                break
    collected.reverse()
    return collected


def format_user_error(exc: Exception, *, mode: str) -> str:
    msg = str(exc)
    lower = msg.lower()
    if any(k in lower for k in ("11434", "ollama")) or (mode.startswith("local-") and "cannot connect" in lower):
        return "本地 Ollama (11434) 未启动：请在终端运行 ollama serve，或在右上角控制台(⌘K)切换模式。"
    if any(k in lower for k in ("18301", "18202", "18302", "cannot connect", "connection refused")):
        return "远端推理服务未连通：请检查隧道或网络，或在控制台(⌘K)切换至 local-onnx / local-lite 本地模式。"
    return msg


class VoiceSession:
    """Single-session streaming orchestrator with task/round telemetry, local tools, and instant barge-in."""

    def __init__(
        self,
        config: VoiceConfig,
        send_json: SendJsonFn,
        send_bytes: SendBytesFn,
        *,
        vad: SileroVad | None = None,
        asr: Any | None = None,
        llm: Any | None = None,
        tts: Any | None = None,
        toolbox: AssistantToolbox | None = None,
        telemetry: SessionTelemetry | None = None,
        hw_profile: HardwareProfile | None = None,
        resolved_mode: str | None = None,
        svad_checker: SvadChecker | None = None,
        hotwords_provider: HintProvider | None = None,
        context_provider: HintProvider | None = None,
    ) -> None:
        self.config, self._send_json, self._send_bytes = config, send_json, send_bytes
        self._hw = hw_profile or detect_hardware()
        self._mode = resolved_mode or (config.mode if config.mode != "auto" else "remote")

        self._vad = vad or SileroVad(config.vad_model_path, threshold=config.vad_threshold, silence_ms=config.silence_ms, min_speech_ms=config.min_speech_ms, pre_roll_ms=config.pre_roll_ms)
        self._asr: Any = asr or build_asr_backend(config, mode=self._mode, on_partial=self._on_asr_partial)
        self._llm: Any = llm or build_llm_backend(config, mode=self._mode)
        self._tts: Any = tts or build_tts_backend(config, mode=self._mode)
        self._toolbox = toolbox or AssistantToolbox(hw_profile=self._hw, active_mode=self._mode, on_timer=self._on_timer_fired)
        self._telemetry = telemetry or SessionTelemetry(
            log_dir=Path(config.log_dir).expanduser() if config.log_dir else None,
            meta={"mode": self._mode, "tier": self._hw.tier, "chip": self._hw.chip, "ram_gb": self._hw.ram_gb, "model": config.active_model(self._mode), "persona": config.persona, "voice": config.tts_voice, "rss_mb": get_process_rss_mb()},
        )

        self._state: SessionState = "idle"
        self._turn_id = self._barge_in_streak = 0
        self._active_task: asyncio.Task[None] | None = None
        self._warmup_task: asyncio.Task[None] | None = None
        self._context_inject_task: asyncio.Task[None] | None = None
        self._svad_checker = svad_checker
        self._hotwords_provider = hotwords_provider
        self._context_provider = context_provider
        self._speech_active = self._welcomed = False
        self._sent_partial_in_utterance = False
        self._latest_asr_partial = ""
        self._playback_until = 0.0
        self._playback_started_at = 0.0
        self._closed = False
        self._history: list[dict[str, str]] = []
        self._round_origins: dict[int, float] = {}
        self._round_playback_ms: dict[int, float] = {}

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @property
    def task_id(self) -> str:
        return self._telemetry.task_id

    @property
    def telemetry(self) -> SessionTelemetry:
        return self._telemetry

    def _schedule_llm_warmup(self) -> None:
        if not self._mode.startswith("local-") or not callable(getattr(self._llm, "warmup", None)):
            return
        if self._warmup_task is not None and not self._warmup_task.done():
            self._warmup_task.cancel()

        async def _run_warm() -> None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._llm.warmup()

        self._warmup_task = asyncio.create_task(_run_warm())

    async def _default_hotwords(self) -> list[str]:
        words = list(self.config.asr_hotwords)
        if self.config.enable_tools:
            words.extend(self._toolbox.tool_names)
        return words

    async def _default_context_sentences(self) -> list[str]:
        return extract_recent_context_sentences(self._history)

    def _schedule_asr_context_injection(self) -> None:
        configure = getattr(self._asr, "configure_context", None)
        if not callable(configure):
            return
        if self._context_inject_task is not None and not self._context_inject_task.done():
            self._context_inject_task.cancel()

        async def _inject() -> None:
            hw_provider = self._hotwords_provider or self._default_hotwords
            ctx_provider = self._context_provider or self._default_context_sentences
            hotwords, context_sentences, errors = await resolve_asr_context_hints(
                hw_provider,
                ctx_provider,
                timeout_ms=self.config.asr_context_timeout_ms,
            )
            if hotwords or context_sentences:
                with contextlib.suppress(Exception):
                    await configure(hotwords=hotwords, context_sentences=context_sentences)
            if hotwords or context_sentences or errors:
                self._telemetry.log_event(
                    "asr_context_injected",
                    hotwords_count=len(hotwords),
                    context_count=len(context_sentences),
                    degraded=sorted(errors.keys()),
                )

        self._context_inject_task = asyncio.create_task(_inject())

    async def _emit_clear_transcript(self, *, reason: str, force: bool = False) -> None:
        should_clear = self._sent_partial_in_utterance or force
        self._sent_partial_in_utterance = False
        if not should_clear:
            return
        self._telemetry.log_event("asr_noise_cleared", round_id=self._turn_id + 1, reason=reason)
        await self._send_json(
            {"type": "transcript", "role": "user", "text": "", "final": True, "clear": True, "reason": reason}
        )

    async def _check_svad_noise_veto(self, transcript: str) -> tuple[bool, str]:
        if self._svad_checker is None:
            return False, "no_checker"
        timeout_s = max(0.01, self.config.svad_veto_wait_ms / 1000.0)
        try:
            vetoed = bool(await asyncio.wait_for(self._svad_checker(transcript), timeout=timeout_s))
            return (True, "svad_noise_veto") if vetoed else (False, "svad_passed")
        except TimeoutError:
            self._telemetry.log_event("svad_veto_timeout", wait_ms=self.config.svad_veto_wait_ms)
            return False, "svad_timeout_release"
        except _UPSTREAM_ERRORS as exc:
            logger.debug("SVAD veto check failed, degrading gracefully: %s", exc)
            return False, "svad_error_release"

    async def start(self) -> None:
        if callable(warmup := getattr(self._tts, "warmup", None)):
            with contextlib.suppress(Exception):
                await warmup()
        self._schedule_llm_warmup()
        self._schedule_asr_context_injection()
        await self._send_json({
            "type": "ready", "task_id": self.task_id, "log_path": str(self._telemetry.log_path),
            "mode": self._mode, "tier": self._hw.tier, "chip": self._hw.chip, "ram_gb": self._hw.ram_gb,
            "rss_mb": get_process_rss_mb(), "sample_rate": getattr(self._tts, "sample_rate", self.config.tts_sample_rate),
            "model": self.config.active_model(self._mode), "voice": self.config.tts_voice, "persona": self.config.persona,
            "silence_ms": self.config.silence_ms, "vad_threshold": self.config.vad_threshold,
            "barge_in_frames": self.config.barge_in_frames, "playback_speed": self.config.playback_speed,
            "enable_tools": self.config.enable_tools, "tools": self._toolbox.tool_names if self.config.enable_tools else [],
            "voices": LOCAL_VOICE_PRESETS if self._mode in {"local-onnx", "local-mlx"} else VOICE_PRESETS,
            "personas": [{"id": pid, "label": info["label"]} for pid, info in PERSONA_PRESETS.items()],
        })
        await self._set_state("idle")

    async def _set_state(self, state: SessionState) -> None:
        if state != self._state:
            self._state = state
            await self._send_json({"type": "state", "state": state})

    async def _on_asr_partial(self, text: str) -> None:
        self._latest_asr_partial = text.strip()
        if self._latest_asr_partial:
            self._sent_partial_in_utterance = True
        self._telemetry.log_event("asr_partial", round_id=self._turn_id + 1, text=text[:120])
        await self._send_json({"type": "transcript", "role": "user", "text": text, "final": False})

    async def _on_timer_fired(self, message: str) -> None:
        if self._closed:
            return
        self._telemetry.log_event("timer_fired", text=message)
        await self._send_json({"type": "tool_event", "task_id": self.task_id, "round_id": self._turn_id, "name": "set_timer", "result": message, "elapsed_ms": 0.0})
        if not self._is_ai_busy():
            self._turn_id += 1
            self._active_task = asyncio.create_task(self._run_welcome(self._turn_id, message))

    def _resolve_silence_frames(self) -> int:
        p = self._latest_asr_partial
        if not p:
            return self._vad.silence_frames
        if any(p.lower().endswith(s) for s in _CONTINUATION_SUFFIXES):
            return max(self._vad.silence_frames, round(self.config.hold_silence_ms / FRAME_MS))
        if len(p) >= 4 and p[-1] in _TERMINAL_PUNCT:
            return max(1, round(self.config.fast_silence_ms / FRAME_MS))
        return self._vad.silence_frames

    async def interrupt(self, *, reason: str = "manual_or_barge_in") -> None:
        interrupted_round, was_busy = self._turn_id, self._is_ai_busy()
        if was_busy:
            self._turn_id += 1
        self._playback_until = 0.0
        self._playback_started_at = 0.0
        task, self._active_task = self._active_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if was_busy:
            self._telemetry.log_event("barge_in", round_id=interrupted_round, reason=reason, new_turn_id=self._turn_id)
        await self._send_json({"type": "interrupt", "task_id": self.task_id, "turn_id": self._turn_id, "round_id": interrupted_round})
        if self._state in {"thinking", "speaking"}:
            await self._set_state("listening" if self._speech_active else "idle")

    async def clear_history(self) -> None:
        await self.interrupt(reason="clear_history")
        self._history.clear()
        self._welcomed = False
        self._telemetry.log_event("history_cleared")
        await self._send_json({"type": "cleared"})

    async def update_config(
        self,
        *,
        mode: str | None = None,
        voice: str | None = None,
        persona: str | None = None,
        silence_ms: int | None = None,
        vad_threshold: float | None = None,
        barge_in_frames: int | None = None,
        enable_tools: bool | None = None,
        system_prompt: str | None = None,
        playback_speed: float | None = None,
    ) -> None:
        changed: dict[str, Any] = {}
        if mode is not None and mode != self._mode:
            await self.interrupt(reason="mode_switch")
            old_asr, old_llm, old_tts = self._asr, self._llm, self._tts
            self._mode = mode
            self._toolbox.set_mode(mode)
            self._asr = build_asr_backend(self.config, mode=mode, on_partial=self._on_asr_partial)
            self._llm = build_llm_backend(self.config, mode=mode)
            self._tts = build_tts_backend(self.config, mode=mode)
            if callable(warmup := getattr(self._tts, "warmup", None)):
                with contextlib.suppress(Exception):
                    await warmup()
            self._schedule_llm_warmup()
            for old in (old_asr, old_llm, old_tts):
                with contextlib.suppress(Exception):
                    await old.close()
            changed["mode"] = mode
        if voice is not None:
            self.config.tts_voice = voice.strip()
            if callable(setter := getattr(self._tts, "set_voice", None)):
                setter(self.config.tts_voice)
            changed["voice"] = self.config.tts_voice
        if persona is not None and persona in PERSONA_PRESETS and persona != self.config.persona:
            if self._is_ai_busy():
                await self.interrupt(reason="persona_switch")
            preset = PERSONA_PRESETS[persona]
            self.config.persona, self.config.system_prompt, self.config.welcome_message = persona, preset["prompt"], preset["welcome"]
            self._history.clear()
            self._welcomed = False
            changed["persona"] = persona
        if system_prompt is not None and system_prompt.strip():
            self.config.system_prompt = system_prompt.strip()
            changed["system_prompt"] = True
        if silence_ms is not None:
            c = max(160, min(1000, int(silence_ms)))
            self.config.silence_ms, self.config.fast_silence_ms, self.config.hold_silence_ms = c, max(160, c - 100), min(700, c + 180)
            self._vad.set_silence_ms(c)
            changed["silence_ms"] = c
        if vad_threshold is not None:
            self.config.vad_threshold = self._vad.threshold = round(max(0.25, min(0.9, float(vad_threshold))), 2)
            changed["vad_threshold"] = self.config.vad_threshold
        if barge_in_frames is not None:
            self.config.barge_in_frames = max(1, min(6, int(barge_in_frames)))
            changed["barge_in_frames"] = self.config.barge_in_frames
        if enable_tools is not None:
            self.config.enable_tools = bool(enable_tools)
            changed["enable_tools"] = self.config.enable_tools
        if playback_speed is not None:
            self.config.playback_speed = round(max(0.8, min(1.6, float(playback_speed))), 2)
            changed["playback_speed"] = self.config.playback_speed
        if changed:
            self._telemetry.log_event("config_change", **changed)
        await self._send_json({
            "type": "config_updated", "task_id": self.task_id, "mode": self._mode, "model": self.config.active_model(self._mode),
            "sample_rate": getattr(self._tts, "sample_rate", self.config.tts_sample_rate),
            "voice": self.config.tts_voice, "persona": self.config.persona,
            "silence_ms": self.config.silence_ms, "vad_threshold": self.config.vad_threshold,
            "barge_in_frames": self.config.barge_in_frames, "enable_tools": self.config.enable_tools,
            "playback_speed": self.config.playback_speed, "rss_mb": get_process_rss_mb(),
        })

    async def handle_welcome(self) -> None:
        greeting = self.config.welcome_message.strip()
        if not greeting or self._welcomed or self._history or self._has_active_turn():
            return
        self._welcomed = True
        self._turn_id += 1
        self._telemetry.log_event("welcome_start", round_id=self._turn_id, text=greeting)
        self._active_task = asyncio.create_task(self._run_welcome(self._turn_id, greeting))

    async def _run_welcome(self, tid: int, greeting: str) -> None:
        async def _single() -> AsyncIterator[str]:
            yield greeting

        header, sent_first = struct.pack("<I", tid), False
        try:
            await self._send_json({"type": "assistant_delta", "task_id": self.task_id, "round_id": tid, "turn_id": tid, "delta": greeting})
            async for pcm in self._tts.synthesize_stream(f"welcome-{tid}", _single()):
                if tid != self._turn_id:
                    break
                if not sent_first:
                    sent_first = True
                    await self._set_state("speaking")
                self._account_audio(pcm)
                await self._send_bytes(header + pcm)
            if tid == self._turn_id:
                await self._send_json({"type": "audio_end", "turn_id": tid})
                self._history.append({"role": "assistant", "content": greeting})
                await self._send_json({"type": "assistant_done", "task_id": self.task_id, "round_id": tid, "turn_id": tid, "text": greeting})
        except asyncio.CancelledError:
            raise
        except _UPSTREAM_ERRORS as exc:
            logger.debug("Welcome skipped: %s", exc)
        finally:
            if tid == self._turn_id:
                await self._set_state("listening" if self._speech_active else "idle")

    def _has_active_turn(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    def _is_ai_busy(self) -> bool:
        return self._has_active_turn() or time.perf_counter() < self._playback_until

    def _account_audio(self, pcm_bytes: bytes) -> None:
        now = time.perf_counter()
        if now >= self._playback_until:
            self._playback_started_at = now
        sr = max(8_000, int(getattr(self._tts, "sample_rate", self.config.tts_sample_rate) or 24_000))
        self._playback_until = max(self._playback_until, now) + len(pcm_bytes) / 2.0 / float(sr)

    async def handle_audio(self, pcm_16k: bytes) -> None:
        silence_override = self._resolve_silence_frames() if self._speech_active else None
        for ev in self._vad.process(pcm_16k, silence_frames_override=silence_override):
            in_grace = (time.perf_counter() - self._playback_started_at) * 1000.0 < self.config.barge_in_grace_ms
            if self._is_ai_busy() and not in_grace:
                if ev.kind in {"speech_start", "speech_chunk"} and ev.prob >= self.config.vad_threshold:
                    self._barge_in_streak += 1
                    if self._barge_in_streak >= self.config.barge_in_frames:
                        self._barge_in_streak = 0
                        await self.interrupt(reason="voice_barge_in")
                else:
                    self._barge_in_streak = 0

            if ev.kind == "speech_start":
                self._speech_active, self._latest_asr_partial = True, ""
                self._sent_partial_in_utterance = False
                self._schedule_asr_context_injection()
                self._telemetry.log_event("vad_speech_start", prob=round(ev.prob, 3))
                if not self._has_active_turn():
                    await self._set_state("listening")
                try:
                    await self._asr.send_audio(ev.pcm)
                except _UPSTREAM_ERRORS as exc:
                    self._telemetry.log_event("error", stage="asr_connect", message=str(exc))
                    await self._send_json({"type": "error", "message": f"ASR 连接失败: {exc}"})
            elif ev.kind == "speech_chunk":
                try:
                    await self._asr.send_audio(ev.pcm)
                except _UPSTREAM_ERRORS as exc:
                    self._telemetry.log_event("error", stage="asr_send", message=str(exc))
                    await self._send_json({"type": "error", "message": f"ASR 发送失败: {exc}"})
            elif ev.kind == "speech_abort":
                self._speech_active, self._barge_in_streak, self._latest_asr_partial = False, 0, ""
                self._telemetry.log_event("vad_speech_abort")
                await self._asr.reset()
                await self._emit_clear_transcript(reason="speech_abort")
                if not self._has_active_turn():
                    await self._set_state("idle")
            elif ev.kind == "speech_end":
                self._speech_active, self._barge_in_streak, self._latest_asr_partial = False, 0, ""
                self._telemetry.log_event("eou_triggered", silence_ms=(silence_override or self._vad.silence_frames) * FRAME_MS)
                try:
                    await self._asr.send_audio(ev.pcm)
                    t_end = time.perf_counter()
                    transcript = (await self._asr.finish()).strip()
                    await self._asr.reset()
                    asr_ms = round((time.perf_counter() - t_end) * 1000.0, 1)
                except _UPSTREAM_ERRORS as exc:
                    await self._asr.reset()
                    self._telemetry.log_event("error", stage="asr_finish", message=str(exc))
                    await self._send_json({"type": "error", "message": f"ASR 识别失败: {exc}"})
                    if not self._has_active_turn():
                        await self._set_state("idle")
                    continue
                if not transcript or is_noise_utterance(transcript):
                    await self._emit_clear_transcript(
                        reason="noise_utterance" if transcript else "empty_transcript",
                    )
                    if not self._has_active_turn():
                        await self._set_state("idle")
                    continue
                vetoed, veto_reason = await self._check_svad_noise_veto(transcript)
                if vetoed:
                    await self._emit_clear_transcript(reason=veto_reason, force=True)
                    if not self._has_active_turn():
                        await self._set_state("idle")
                    continue
                self._sent_partial_in_utterance = False
                await self._start_turn(transcript, asr_ms=asr_ms, t_origin=t_end)

    async def handle_playback_start(
        self,
        round_id: int,
        *,
        text_idx: int = 0,
        client_offset_ms: float | None = None,
    ) -> dict[str, Any]:
        if client_offset_ms is not None:
            ms = max(0.0, float(client_offset_ms))
        elif (origin := self._round_origins.get(round_id)) is not None:
            ms = max(0.0, (time.perf_counter() - origin) * 1000.0)
        else:
            ms = 0.0
        self._round_playback_ms[round_id] = round(ms, 1)
        return self._telemetry.record_playback_start(round_id=round_id, text_idx=text_idx, playback_start_ms=ms)

    async def handle_text(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        if self._is_ai_busy():
            await self.interrupt(reason="new_text_turn")
        await self._start_turn(cleaned, asr_ms=0.0, t_origin=time.perf_counter())

    async def _start_turn(self, user_text: str, *, asr_ms: float, t_origin: float) -> None:
        if self._is_ai_busy():
            await self.interrupt(reason="superseded_by_new_turn")
        self._turn_id += 1
        tid = self._turn_id
        self._telemetry.log_event("asr_final", round_id=tid, text=user_text, asr_ms=asr_ms)
        await self._send_json({"type": "transcript", "role": "user", "text": user_text, "final": True, "task_id": self.task_id, "round_id": tid, "turn_id": tid})
        await self._set_state("thinking")
        self._active_task = asyncio.create_task(self._run_turn(tid, user_text, asr_ms=asr_ms, t_origin=t_origin))

    async def _stream_llm(self, messages: list[dict[str, Any]], *, allow_tools: bool) -> AsyncIterator[LlmChunk]:
        if hasattr(self._llm, "stream_chat_with_tools"):
            tools = self._toolbox.openai_schemas() if (allow_tools and self.config.enable_tools) else None
            async for chunk in self._llm.stream_chat_with_tools(messages, tools=tools):
                yield chunk
            return
        async for delta in self._llm.stream_chat(messages):
            if delta:
                yield LlmChunk(kind="text", text=delta)

    def _build_system_prompt(self) -> str:
        return (
            f"{self.config.system_prompt}\n"
            f"当前本机实时时间：{format_local_datetime()}。"
            "当用户询问现在几点、今天日期或星期时，必须严格以此实时时间为准，不得猜测或编造。"
        )

    async def _run_turn(self, tid: int, user_text: str, *, asr_ms: float, t_origin: float) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt()},
            *self._history[-(self.config.max_history_turns * 2) :],
            {"role": "user", "content": user_text},
        ]
        clause_q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=max(1, self.config.tts_clause_queue_size))
        reply_parts: list[str] = []
        tools_used: list[str] = []
        self._round_origins[tid] = t_origin
        if len(self._round_origins) > 64:
            oldest = sorted(self._round_origins)[:-64]
            for old_id in oldest:
                self._round_origins.pop(old_id, None)
                self._round_playback_ms.pop(old_id, None)
        t_llm_start = time.perf_counter()
        t_llm_first: float | None = None
        t_first_clause: float | None = None
        first_sentence_ms: float | None = None
        tn_first_ms: float | None = None
        first_audio_ms: float | None = None
        sentence_count = 0
        llm_ms = tts_ms = total_ms = 0.0

        async def _enqueue_clause(clause: str) -> None:
            nonlocal t_first_clause, first_sentence_ms, tn_first_ms, sentence_count
            idx = sentence_count
            sentence_count += 1
            now = time.perf_counter()
            if idx == 0:
                t_first_clause = now
                first_sentence_ms = round((now - t_origin) * 1000.0, 1)
                tn_first_ms = round((now - t_origin) * 1000.0, 1)
            self._telemetry.log_event(
                "sentence_ready",
                round_id=tid,
                text_idx=idx,
                chars=len(clause),
                first_sentence_ms=first_sentence_ms if idx == 0 else None,
                tn_first_ms=tn_first_ms if idx == 0 else None,
            )
            await clause_q.put(clause)

        async def _emit_delta(delta: str, chunker: SentenceChunker) -> None:
            nonlocal t_llm_first
            if t_llm_first is None:
                t_llm_first = time.perf_counter()
                self._telemetry.log_event("llm_first_token", round_id=tid, llm_ttft_ms=round((t_llm_first - t_llm_start) * 1000.0, 1))
            reply_parts.append(delta)
            await self._send_json({"type": "assistant_delta", "task_id": self.task_id, "round_id": tid, "turn_id": tid, "delta": delta})
            for clause in chunker.feed(delta):
                await _enqueue_clause(clause)

        async def _llm_producer() -> None:
            nonlocal t_first_clause
            chunker = SentenceChunker(
                first_min_chars=self.config.first_clause_min_chars,
                first_max_chars=self.config.first_clause_max_chars,
                first_max_cjk_chars=self.config.local_first_clause_max_cjk_chars if self._mode == "local-onnx" else None,
                next_soft_chars=self.config.next_clause_soft_chars,
                first_short_cut=self.config.first_clause_short_cut,
            )
            try:
                tool_calls: list[LlmChunk] = []
                async for ch in self._stream_llm(messages, allow_tools=True):
                    if tid != self._turn_id:
                        return
                    if ch.kind == "tool_call":
                        tool_calls.append(ch)
                    elif ch.text:
                        await _emit_delta(ch.text, chunker)

                if tool_calls and tid == self._turn_id:
                    messages.append({
                        "role": "assistant", "content": "".join(reply_parts),
                        "tool_calls": [{"id": tc.tool_id, "type": "function", "function": {"name": tc.tool_name, "arguments": json.dumps(tc.tool_args, ensure_ascii=False)}} for tc in tool_calls],
                    })
                    direct_results: list[str] = []
                    for tc in tool_calls:
                        t_tool = time.perf_counter()
                        self._telemetry.log_event("tool_call", round_id=tid, tool=tc.tool_name, args=tc.tool_args)
                        res = await self._toolbox.execute(tc.tool_name, tc.tool_args)
                        ms = round((time.perf_counter() - t_tool) * 1000.0, 1)
                        tools_used.append(tc.tool_name)
                        direct_results.append(res)
                        self._telemetry.log_event("tool_result", round_id=tid, tool=tc.tool_name, result=res[:200], tool_ms=ms)
                        await self._send_json({"type": "tool_event", "task_id": self.task_id, "round_id": tid, "name": tc.tool_name, "args": tc.tool_args, "result": res, "elapsed_ms": ms})
                        messages.append({"role": "tool", "tool_call_id": tc.tool_id, "name": tc.tool_name, "content": res})

                    followed = False
                    with contextlib.suppress(*_UPSTREAM_ERRORS):
                        async for ch in self._stream_llm(messages, allow_tools=False):
                            if tid != self._turn_id:
                                return
                            if ch.kind == "text" and ch.text:
                                followed = True
                                await _emit_delta(ch.text, chunker)
                    if not followed and direct_results:
                        await _emit_delta(" ".join(direct_results), chunker)

                if (tail := chunker.flush()) and tid == self._turn_id:
                    await _enqueue_clause(tail)
            finally:
                try:
                    clause_q.put_nowait(None)
                except asyncio.QueueFull:
                    if tid == self._turn_id:
                        await clause_q.put(None)

        async def _clauses() -> AsyncIterator[str]:
            while (item := await clause_q.get()) is not None:
                yield item

        producer, header, sent_first = asyncio.create_task(_llm_producer()), struct.pack("<I", tid), False
        try:
            async for pcm in self._tts.synthesize_stream(f"{self.task_id}-r{tid}", _clauses()):
                if tid != self._turn_id:
                    break
                if not sent_first:
                    sent_first, now = True, time.perf_counter()
                    llm_ms = round(((t_llm_first or now) - t_llm_start) * 1000.0, 1)
                    tts_ms = round((now - (t_first_clause or t_llm_start)) * 1000.0, 1)
                    total_ms = round((now - t_origin) * 1000.0, 1)
                    first_audio_ms = total_ms
                    self._telemetry.log_event(
                        "tts_first_chunk",
                        round_id=tid,
                        text_idx=0,
                        asr_ms=asr_ms,
                        llm_ttft_ms=llm_ms,
                        tts_ttfa_ms=tts_ms,
                        e2e_ttfa_ms=total_ms,
                        first_sentence_ms=first_sentence_ms,
                        tn_first_ms=tn_first_ms,
                        first_audio_ms=first_audio_ms,
                    )
                    await self._set_state("speaking")
                    await self._send_json({
                        "type": "latency",
                        "task_id": self.task_id,
                        "round_id": tid,
                        "turn_id": tid,
                        "text_idx": 0,
                        "asr_ms": asr_ms,
                        "llm_ms": llm_ms,
                        "tts_ms": tts_ms,
                        "total_ms": total_ms,
                        "first_sentence_ms": first_sentence_ms,
                        "tn_first_ms": tn_first_ms,
                        "first_audio_ms": first_audio_ms,
                        "rss_mb": get_process_rss_mb(),
                    })
                self._account_audio(pcm)
                await self._send_bytes(header + pcm)

            await producer
            failed_sentences = list(getattr(self._tts, "last_failed_sentences", None) or ())
            for failure in failed_sentences:
                self._telemetry.log_event(
                    "sentence_failed",
                    round_id=tid,
                    text_idx=failure.get("text_idx"),
                    message=str(failure.get("error") or "sentence synthesis failed")[:200],
                )
            failed_sentence_count = len(failed_sentences)
            zero_audio = tid == self._turn_id and sentence_count > 0 and not sent_first
            if zero_audio:
                self._telemetry.log_event(
                    "zero_audio_round",
                    round_id=tid,
                    sentence_count=sentence_count,
                    failed_sentence_count=failed_sentence_count,
                )
                await self._send_json({
                    "type": "warning",
                    "code": "zero_audio_round",
                    "task_id": self.task_id,
                    "round_id": tid,
                    "turn_id": tid,
                    "sentence_count": sentence_count,
                    "failed_sentence_count": failed_sentence_count,
                    "message": "本轮语音合成未产出有效音频。",
                })
            elif failed_sentence_count > 0 and tid == self._turn_id:
                await self._send_json({
                    "type": "warning",
                    "code": "sentence_failed",
                    "task_id": self.task_id,
                    "round_id": tid,
                    "turn_id": tid,
                    "sentence_count": sentence_count,
                    "failed_sentence_count": failed_sentence_count,
                    "message": f"本轮有 {failed_sentence_count} 句语音合成失败。",
                })
            if tid == self._turn_id and sent_first:
                await self._send_json({"type": "audio_end", "turn_id": tid, "sentence_count": sentence_count})
            if tid == self._turn_id and (reply_text := "".join(reply_parts).strip()):
                self._history.extend([{"role": "user", "content": user_text}, {"role": "assistant", "content": reply_text}])
                max_msgs = max(0, self.config.max_history_turns * 2)
                if max_msgs == 0:
                    self._history.clear()
                elif len(self._history) > max_msgs:
                    self._history = self._history[-max_msgs:]
                self._telemetry.record_round_summary(
                    round_id=tid,
                    user_text=user_text,
                    assistant_text=reply_text,
                    asr_ms=asr_ms,
                    llm_ttft_ms=llm_ms,
                    tts_ttfa_ms=tts_ms,
                    e2e_ttfa_ms=total_ms,
                    tools_used=tools_used,
                    mode=self._mode,
                    rss_mb=get_process_rss_mb(),
                    first_sentence_ms=first_sentence_ms,
                    tn_first_ms=tn_first_ms,
                    first_audio_ms=first_audio_ms,
                    playback_start_ms=self._round_playback_ms.get(tid),
                    sentence_count=sentence_count,
                    failed_sentence_count=failed_sentence_count,
                    zero_audio=zero_audio,
                )
                await self._send_json({"type": "assistant_done", "task_id": self.task_id, "round_id": tid, "turn_id": tid, "text": reply_text, "sentence_count": sentence_count, "failed_sentence_count": failed_sentence_count, "zero_audio": zero_audio})
        except asyncio.CancelledError:
            producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer
            self._telemetry.record_round_summary(
                round_id=tid, user_text=user_text, assistant_text="".join(reply_parts).strip(),
                asr_ms=asr_ms, llm_ttft_ms=llm_ms, tts_ttfa_ms=tts_ms, e2e_ttfa_ms=total_ms,
                interrupted=True, tools_used=tools_used, mode=self._mode, rss_mb=get_process_rss_mb(),
                first_sentence_ms=first_sentence_ms, tn_first_ms=tn_first_ms,
                first_audio_ms=first_audio_ms, playback_start_ms=self._round_playback_ms.get(tid),
                sentence_count=sentence_count,
            )
            raise
        except _UPSTREAM_ERRORS as exc:
            producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer
            self._telemetry.log_event("error", round_id=tid, stage="turn", message=str(exc))
            self._telemetry.record_round_summary(
                round_id=tid, user_text=user_text, assistant_text="".join(reply_parts).strip(),
                asr_ms=asr_ms, llm_ttft_ms=llm_ms, tts_ttfa_ms=tts_ms, e2e_ttfa_ms=total_ms,
                tools_used=tools_used, mode=self._mode, rss_mb=get_process_rss_mb(), error=str(exc),
                first_sentence_ms=first_sentence_ms, tn_first_ms=tn_first_ms,
                first_audio_ms=first_audio_ms, playback_start_ms=self._round_playback_ms.get(tid),
                sentence_count=sentence_count,
            )
            if tid == self._turn_id:
                await self._send_json({"type": "error", "message": format_user_error(exc, mode=self._mode)})
        finally:
            if tid == self._turn_id:
                await self._set_state("listening" if self._speech_active else "idle")

    async def close(self) -> None:
        self._closed = True
        for task in (self._warmup_task, self._context_inject_task, self._active_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._telemetry.log_event("session_end", rss_mb=get_process_rss_mb())
        self._telemetry.close()
        await self._toolbox.close()
        await self._asr.close()
        await self._llm.close()
        await self._tts.close()
