"""Minimal, rock-solid streaming voice session: VAD -> ASR -> LLM (+Tools) -> TTS + Task/Round Telemetry."""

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

from .backends import LOCAL_VOICE_PRESETS, build_asr_backend, build_tts_backend
from .config import PERSONA_PRESETS, VOICE_PRESETS, VoiceConfig
from .hardware import HardwareProfile, detect_hardware, get_process_rss_mb
from .llm import LlmChunk, SentenceChunker, StreamingLlm
from .telemetry import SessionTelemetry
from .tools import AssistantToolbox
from .vad import FRAME_MS, SileroVad

logger = logging.getLogger(__name__)
_UPSTREAM_ERRORS = (aiohttp.ClientError, OSError, TimeoutError, RuntimeError, ValueError)
SessionState = Literal["idle", "listening", "thinking", "speaking"]
SendJsonFn = Callable[[dict[str, Any]], Awaitable[None]]
SendBytesFn = Callable[[bytes], Awaitable[None]]

_TERMINAL_PUNCT = frozenset("。！？.!?")
_CONTINUATION_SUFFIXES = (
    "，",
    "、",
    ",",
    ";",
    ":",
    "就是",
    "然后",
    "但是",
    "因为",
    "如果",
    "所以",
    "那个",
    "还有",
    "不过",
    "而且",
    " and",
    " but",
    " so",
    " because",
    " or",
)
_PUNCT_STRIP_RE = re.compile(r"[\s，。！？；：、,.!?;:~～…—\-]+")
_FILLER_NOISE = frozenset(
    {
        "嗯",
        "啊",
        "哦",
        "呃",
        "哎",
        "呵",
        "哈",
        "额",
        "唔",
        "唉",
        "诶",
        "呀",
        "um",
        "uh",
        "hmm",
        "hm",
        "ah",
        "eh",
    }
)


def is_noise_utterance(text: str) -> bool:
    """Filter isolated single-syllable filler noise while keeping real short commands."""
    core = _PUNCT_STRIP_RE.sub("", text).lower()
    if not core:
        return True
    return core in _FILLER_NOISE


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
    ) -> None:
        self.config = config
        self._send_json = send_json
        self._send_bytes = send_bytes
        self._hw = hw_profile or detect_hardware()
        self._mode = resolved_mode or (config.mode if config.mode != "auto" else "remote")

        self._vad = vad or SileroVad(
            config.vad_model_path,
            threshold=config.vad_threshold,
            silence_ms=config.silence_ms,
            min_speech_ms=config.min_speech_ms,
            pre_roll_ms=config.pre_roll_ms,
        )
        self._asr: Any = asr or build_asr_backend(
            config,
            mode=self._mode,
            on_partial=self._on_asr_partial,
        )
        self._llm: Any = llm or StreamingLlm(
            config.llm_base_url,
            config.llm_model,
            config.llm_api_key,
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
        )
        self._tts: Any = tts or build_tts_backend(config, mode=self._mode)

        self._toolbox = toolbox or AssistantToolbox(
            hw_profile=self._hw,
            active_mode=self._mode,
            on_timer=self._on_timer_fired,
        )
        log_dir = Path(config.log_dir).expanduser() if config.log_dir else None
        self._telemetry = telemetry or SessionTelemetry(
            log_dir=log_dir,
            meta={
                "mode": self._mode,
                "tier": self._hw.tier,
                "chip": self._hw.chip,
                "ram_gb": self._hw.ram_gb,
                "model": config.llm_model,
                "persona": config.persona,
                "voice": config.tts_voice,
                "rss_mb": get_process_rss_mb(),
            },
        )

        self._state: SessionState = "idle"
        self._turn_id = 0
        self._active_task: asyncio.Task[None] | None = None
        self._barge_in_streak = 0
        self._speech_active = False
        self._latest_asr_partial = ""
        self._welcomed = False
        self._playback_until = 0.0
        self._history: list[dict[str, str]] = []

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

    def _voice_catalog(self) -> list[dict[str, str]]:
        if self._mode == "local-onnx":
            return LOCAL_VOICE_PRESETS
        return VOICE_PRESETS

    async def start(self) -> None:
        warmup = getattr(self._tts, "warmup", None)
        if callable(warmup):
            with contextlib.suppress(Exception):
                await warmup()
        await self._send_json(
            {
                "type": "ready",
                "task_id": self._telemetry.task_id,
                "log_path": str(self._telemetry.log_path),
                "mode": self._mode,
                "tier": self._hw.tier,
                "chip": self._hw.chip,
                "ram_gb": self._hw.ram_gb,
                "rss_mb": get_process_rss_mb(),
                "sample_rate": getattr(self._tts, "sample_rate", self.config.tts_sample_rate),
                "model": self.config.llm_model,
                "voice": self.config.tts_voice,
                "persona": self.config.persona,
                "silence_ms": self.config.silence_ms,
                "vad_threshold": self.config.vad_threshold,
                "barge_in_frames": self.config.barge_in_frames,
                "playback_speed": self.config.playback_speed,
                "enable_tools": self.config.enable_tools,
                "tools": self._toolbox.tool_names if self.config.enable_tools else [],
                "voices": self._voice_catalog(),
                "personas": [
                    {"id": pid, "label": info["label"]} for pid, info in PERSONA_PRESETS.items()
                ],
            }
        )
        await self._set_state("idle")

    async def _set_state(self, state: SessionState) -> None:
        if state != self._state:
            self._state = state
            await self._send_json({"type": "state", "state": state})

    async def _on_asr_partial(self, text: str) -> None:
        self._latest_asr_partial = text.strip()
        self._telemetry.log_event("asr_partial", round_id=self._turn_id + 1, text=text[:120])
        await self._send_json(
            {"type": "transcript", "role": "user", "text": text, "final": False}
        )

    async def _on_timer_fired(self, message: str) -> None:
        """Speak timer reminders proactively when the channel is free."""
        self._telemetry.log_event("timer_fired", text=message)
        await self._send_json(
            {
                "type": "tool_event",
                "task_id": self._telemetry.task_id,
                "round_id": self._turn_id,
                "name": "set_timer",
                "result": message,
                "elapsed_ms": 0.0,
            }
        )
        if not self._is_ai_busy():
            self._turn_id += 1
            tid = self._turn_id
            self._active_task = asyncio.create_task(self._run_welcome(tid, message))

    def _resolve_silence_frames(self) -> int:
        """Lightweight zero-latency semantic endpointing based on streaming ASR partial text."""
        partial = self._latest_asr_partial
        if not partial:
            return self._vad.silence_frames
        lowered = partial.lower()
        if any(lowered.endswith(suffix) for suffix in _CONTINUATION_SUFFIXES):
            return max(self._vad.silence_frames, round(self.config.hold_silence_ms / FRAME_MS))
        if len(partial) >= 4 and partial[-1] in _TERMINAL_PUNCT:
            return max(1, round(self.config.fast_silence_ms / FRAME_MS))
        return self._vad.silence_frames

    async def interrupt(self, *, reason: str = "manual_or_barge_in") -> None:
        """Immediately cancel active generation/TTS and advance turn_id so browser flushes audio."""
        interrupted_round = self._turn_id
        was_busy = self._is_ai_busy()
        self._turn_id += 1
        self._playback_until = 0.0
        task = self._active_task
        self._active_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if was_busy:
            self._telemetry.log_event(
                "barge_in",
                round_id=interrupted_round,
                reason=reason,
                new_turn_id=self._turn_id,
            )
        await self._send_json(
            {
                "type": "interrupt",
                "task_id": self._telemetry.task_id,
                "turn_id": self._turn_id,
                "round_id": interrupted_round,
            }
        )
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
        voice: str | None = None,
        persona: str | None = None,
        silence_ms: int | None = None,
        vad_threshold: float | None = None,
        barge_in_frames: int | None = None,
        enable_tools: bool | None = None,
        system_prompt: str | None = None,
        playback_speed: float | None = None,
    ) -> None:
        """Apply live session-level tuning without restarting."""
        changed: dict[str, Any] = {}
        if voice is not None:
            self.config.tts_voice = voice.strip()
            setter = getattr(self._tts, "set_voice", None)
            if callable(setter):
                setter(self.config.tts_voice)
            changed["voice"] = self.config.tts_voice

        if persona is not None and persona in PERSONA_PRESETS and persona != self.config.persona:
            preset = PERSONA_PRESETS[persona]
            self.config.persona = persona
            self.config.system_prompt = preset["prompt"]
            self.config.welcome_message = preset["welcome"]
            self._history.clear()
            self._welcomed = False
            changed["persona"] = persona

        if system_prompt is not None and system_prompt.strip():
            self.config.system_prompt = system_prompt.strip()
            changed["system_prompt"] = True

        if silence_ms is not None:
            clamped = max(160, min(1000, int(silence_ms)))
            self.config.silence_ms = clamped
            self.config.fast_silence_ms = max(160, clamped - 100)
            self.config.hold_silence_ms = min(700, clamped + 180)
            self._vad.set_silence_ms(clamped)
            changed["silence_ms"] = clamped

        if vad_threshold is not None:
            val = round(max(0.25, min(0.9, float(vad_threshold))), 2)
            self.config.vad_threshold = val
            self._vad.threshold = val
            changed["vad_threshold"] = val

        if barge_in_frames is not None:
            frames = max(1, min(6, int(barge_in_frames)))
            self.config.barge_in_frames = frames
            changed["barge_in_frames"] = frames

        if enable_tools is not None:
            self.config.enable_tools = bool(enable_tools)
            changed["enable_tools"] = self.config.enable_tools

        if playback_speed is not None:
            spd = round(max(0.8, min(1.6, float(playback_speed))), 2)
            self.config.playback_speed = spd
            changed["playback_speed"] = spd

        if changed:
            self._telemetry.log_event("config_change", **changed)

        await self._send_json(
            {
                "type": "config_updated",
                "task_id": self._telemetry.task_id,
                "voice": self.config.tts_voice,
                "persona": self.config.persona,
                "silence_ms": self.config.silence_ms,
                "vad_threshold": self.config.vad_threshold,
                "barge_in_frames": self.config.barge_in_frames,
                "enable_tools": self.config.enable_tools,
                "playback_speed": self.config.playback_speed,
                "rss_mb": get_process_rss_mb(),
            }
        )

    async def handle_welcome(self) -> None:
        """Speak the active persona greeting once on mic start; immediately barge-in interruptible."""
        greeting = self.config.welcome_message.strip()
        if not greeting or self._welcomed or self._history or self._has_active_turn():
            return
        self._welcomed = True
        self._turn_id += 1
        tid = self._turn_id
        self._telemetry.log_event("welcome_start", round_id=tid, text=greeting)
        self._active_task = asyncio.create_task(self._run_welcome(tid, greeting))

    async def _run_welcome(self, tid: int, greeting: str) -> None:
        async def _single_clause() -> AsyncIterator[str]:
            yield greeting

        header = struct.pack("<I", tid)
        sent_first_audio = False
        try:
            await self._send_json(
                {
                    "type": "assistant_delta",
                    "task_id": self._telemetry.task_id,
                    "round_id": tid,
                    "turn_id": tid,
                    "delta": greeting,
                }
            )
            async for pcm_chunk in self._tts.synthesize_stream(f"welcome-{tid}", _single_clause()):
                if tid != self._turn_id:
                    break
                if not sent_first_audio:
                    sent_first_audio = True
                    await self._set_state("speaking")
                self._account_audio(pcm_chunk)
                await self._send_bytes(header + pcm_chunk)
            if tid == self._turn_id:
                await self._send_json({"type": "audio_end", "turn_id": tid})
                self._history.append({"role": "assistant", "content": greeting})
                await self._send_json(
                    {
                        "type": "assistant_done",
                        "task_id": self._telemetry.task_id,
                        "round_id": tid,
                        "turn_id": tid,
                        "text": greeting,
                    }
                )
        except asyncio.CancelledError:
            raise
        except _UPSTREAM_ERRORS as exc:
            logger.debug("Welcome greeting skipped due to TTS error: %s", exc)
        finally:
            if tid == self._turn_id:
                await self._set_state("listening" if self._speech_active else "idle")

    def _has_active_turn(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    def _is_ai_busy(self) -> bool:
        return self._has_active_turn() or time.perf_counter() < self._playback_until

    def _account_audio(self, pcm_bytes: bytes) -> None:
        sr = getattr(self._tts, "sample_rate", self.config.tts_sample_rate)
        dur = len(pcm_bytes) / 2.0 / float(sr)
        now = time.perf_counter()
        self._playback_until = max(self._playback_until, now) + dur

    async def handle_audio(self, pcm_16k: bytes) -> None:
        """Process incoming 16 kHz PCM16LE mic frames through VAD -> Streaming ASR."""
        silence_override = self._resolve_silence_frames() if self._speech_active else None
        events = self._vad.process(pcm_16k, silence_frames_override=silence_override)
        for ev in events:
            if self._is_ai_busy():
                if ev.kind in {"speech_start", "speech_chunk"} and ev.prob >= self.config.vad_threshold:
                    self._barge_in_streak += 1
                    if self._barge_in_streak >= self.config.barge_in_frames:
                        self._barge_in_streak = 0
                        await self.interrupt(reason="voice_barge_in")
                else:
                    self._barge_in_streak = 0

            if ev.kind == "speech_start":
                self._speech_active = True
                self._latest_asr_partial = ""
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
                self._speech_active = False
                self._barge_in_streak = 0
                self._latest_asr_partial = ""
                self._telemetry.log_event("vad_speech_abort")
                await self._asr.reset()
                if not self._has_active_turn():
                    await self._set_state("idle")

            elif ev.kind == "speech_end":
                self._speech_active = False
                self._barge_in_streak = 0
                self._latest_asr_partial = ""
                eou_ms = (silence_override or self._vad.silence_frames) * FRAME_MS
                self._telemetry.log_event("eou_triggered", silence_ms=eou_ms)
                try:
                    await self._asr.send_audio(ev.pcm)
                    t_speech_end = time.perf_counter()
                    transcript = (await self._asr.finish()).strip()
                    await self._asr.reset()
                    t_asr_done = time.perf_counter()
                except _UPSTREAM_ERRORS as exc:
                    await self._asr.reset()
                    self._telemetry.log_event("error", stage="asr_finish", message=str(exc))
                    await self._send_json({"type": "error", "message": f"ASR 识别失败: {exc}"})
                    if not self._has_active_turn():
                        await self._set_state("idle")
                    continue

                if not transcript or is_noise_utterance(transcript):
                    if not self._has_active_turn():
                        await self._set_state("idle")
                    continue

                asr_ms = round((t_asr_done - t_speech_end) * 1000.0, 1)
                await self._start_turn(transcript, asr_ms=asr_ms, t_origin=t_speech_end)

    async def handle_text(self, text: str) -> None:
        """Handle direct text input from the UI."""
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
        await self._send_json(
            {
                "type": "transcript",
                "role": "user",
                "text": user_text,
                "final": True,
                "task_id": self._telemetry.task_id,
                "round_id": tid,
                "turn_id": tid,
            }
        )
        await self._set_state("thinking")

        self._active_task = asyncio.create_task(
            self._run_turn(tid, user_text, asr_ms=asr_ms, t_origin=t_origin)
        )

    async def _stream_llm_chunks(
        self,
        messages: list[dict[str, Any]],
        *,
        allow_tools: bool,
    ) -> AsyncIterator[LlmChunk]:
        if hasattr(self._llm, "stream_chat_with_tools"):
            tools = self._toolbox.openai_schemas() if (allow_tools and self.config.enable_tools) else None
            async for chunk in self._llm.stream_chat_with_tools(messages, tools=tools):
                yield chunk
            return
        async for delta in self._llm.stream_chat(messages):
            if delta:
                yield LlmChunk(kind="text", text=delta)

    async def _run_turn(self, tid: int, user_text: str, *, asr_ms: float, t_origin: float) -> None:
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.config.system_prompt}]
        messages.extend(self._history[-(self.config.max_history_turns * 2) :])
        messages.append({"role": "user", "content": user_text})

        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        full_reply_parts: list[str] = []
        tools_used: list[str] = []
        t_llm_start = time.perf_counter()
        t_llm_first: float | None = None
        t_first_clause: float | None = None
        llm_ms = 0.0
        tts_ms = 0.0
        total_ms = 0.0

        async def _llm_producer() -> None:
            nonlocal t_llm_first, t_first_clause
            chunker = SentenceChunker()
            try:
                tool_calls: list[LlmChunk] = []
                async for chunk in self._stream_llm_chunks(messages, allow_tools=True):
                    if tid != self._turn_id:
                        return
                    if chunk.kind == "tool_call":
                        tool_calls.append(chunk)
                        continue
                    delta = chunk.text
                    if not delta:
                        continue
                    if t_llm_first is None:
                        t_llm_first = time.perf_counter()
                        self._telemetry.log_event(
                            "llm_first_token",
                            round_id=tid,
                            llm_ttft_ms=round((t_llm_first - t_llm_start) * 1000.0, 1),
                        )
                    full_reply_parts.append(delta)
                    await self._send_json(
                        {
                            "type": "assistant_delta",
                            "task_id": self._telemetry.task_id,
                            "round_id": tid,
                            "turn_id": tid,
                            "delta": delta,
                        }
                    )
                    for clause in chunker.feed(delta):
                        if t_first_clause is None:
                            t_first_clause = time.perf_counter()
                        await clause_queue.put(clause)

                if tool_calls and tid == self._turn_id:
                    assistant_tool_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "".join(full_reply_parts) or "",
                        "tool_calls": [
                            {
                                "id": tc.tool_id,
                                "type": "function",
                                "function": {
                                    "name": tc.tool_name,
                                    "arguments": json.dumps(tc.tool_args, ensure_ascii=False),
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                    messages.append(assistant_tool_msg)
                    direct_results: list[str] = []
                    for tc in tool_calls:
                        t_tool = time.perf_counter()
                        self._telemetry.log_event(
                            "tool_call",
                            round_id=tid,
                            tool=tc.tool_name,
                            args=tc.tool_args,
                        )
                        result = await self._toolbox.execute(tc.tool_name, tc.tool_args)
                        tool_ms = round((time.perf_counter() - t_tool) * 1000.0, 1)
                        tools_used.append(tc.tool_name)
                        direct_results.append(result)
                        self._telemetry.log_event(
                            "tool_result",
                            round_id=tid,
                            tool=tc.tool_name,
                            result=result[:200],
                            tool_ms=tool_ms,
                        )
                        await self._send_json(
                            {
                                "type": "tool_event",
                                "task_id": self._telemetry.task_id,
                                "round_id": tid,
                                "name": tc.tool_name,
                                "args": tc.tool_args,
                                "result": result,
                                "elapsed_ms": tool_ms,
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.tool_id,
                                "name": tc.tool_name,
                                "content": result,
                            }
                        )

                    # Ask LLM to summarize the tool result naturally for speech.
                    followup_emitted = False
                    try:
                        async for chunk in self._stream_llm_chunks(messages, allow_tools=False):
                            if tid != self._turn_id:
                                return
                            if chunk.kind != "text" or not chunk.text:
                                continue
                            followup_emitted = True
                            if t_llm_first is None:
                                t_llm_first = time.perf_counter()
                            full_reply_parts.append(chunk.text)
                            await self._send_json(
                                {
                                    "type": "assistant_delta",
                                    "task_id": self._telemetry.task_id,
                                    "round_id": tid,
                                    "turn_id": tid,
                                    "delta": chunk.text,
                                }
                            )
                            for clause in chunker.feed(chunk.text):
                                if t_first_clause is None:
                                    t_first_clause = time.perf_counter()
                                await clause_queue.put(clause)
                    except _UPSTREAM_ERRORS:
                        followup_emitted = False

                    if not followup_emitted and direct_results:
                        fallback_text = " ".join(direct_results)
                        full_reply_parts.append(fallback_text)
                        await self._send_json(
                            {
                                "type": "assistant_delta",
                                "task_id": self._telemetry.task_id,
                                "round_id": tid,
                                "turn_id": tid,
                                "delta": fallback_text,
                            }
                        )
                        for clause in chunker.feed(fallback_text):
                            if t_first_clause is None:
                                t_first_clause = time.perf_counter()
                            await clause_queue.put(clause)

                tail = chunker.flush()
                if tail and tid == self._turn_id:
                    if t_first_clause is None:
                        t_first_clause = time.perf_counter()
                    await clause_queue.put(tail)
            finally:
                await clause_queue.put(None)

        async def _clause_iter() -> AsyncIterator[str]:
            while True:
                item = await clause_queue.get()
                if item is None:
                    break
                yield item

        producer = asyncio.create_task(_llm_producer())
        header = struct.pack("<I", tid)
        sent_first_audio = False

        try:
            async for pcm_chunk in self._tts.synthesize_stream(
                f"{self._telemetry.task_id}-r{tid}", _clause_iter()
            ):
                if tid != self._turn_id:
                    break
                if not sent_first_audio:
                    sent_first_audio = True
                    now = time.perf_counter()
                    llm_ms = round(((t_llm_first or now) - t_llm_start) * 1000.0, 1)
                    tts_ms = round((now - (t_first_clause or t_llm_start)) * 1000.0, 1)
                    total_ms = round((now - t_origin) * 1000.0, 1)
                    self._telemetry.log_event(
                        "tts_first_chunk",
                        round_id=tid,
                        asr_ms=asr_ms,
                        llm_ttft_ms=llm_ms,
                        tts_ttfa_ms=tts_ms,
                        e2e_ttfa_ms=total_ms,
                    )
                    await self._set_state("speaking")
                    await self._send_json(
                        {
                            "type": "latency",
                            "task_id": self._telemetry.task_id,
                            "round_id": tid,
                            "turn_id": tid,
                            "asr_ms": asr_ms,
                            "llm_ms": llm_ms,
                            "tts_ms": tts_ms,
                            "total_ms": total_ms,
                            "rss_mb": get_process_rss_mb(),
                        }
                    )
                self._account_audio(pcm_chunk)
                await self._send_bytes(header + pcm_chunk)

            await producer
            if tid == self._turn_id and sent_first_audio:
                await self._send_json({"type": "audio_end", "turn_id": tid})

            reply_text = "".join(full_reply_parts).strip()
            if tid == self._turn_id and reply_text:
                self._history.append({"role": "user", "content": user_text})
                self._history.append({"role": "assistant", "content": reply_text})
                max_msgs = self.config.max_history_turns * 2
                if len(self._history) > max_msgs:
                    del self._history[:-max_msgs]
                self._telemetry.record_round_summary(
                    round_id=tid,
                    user_text=user_text,
                    assistant_text=reply_text,
                    asr_ms=asr_ms,
                    llm_ttft_ms=llm_ms,
                    tts_ttfa_ms=tts_ms,
                    e2e_ttfa_ms=total_ms,
                    interrupted=False,
                    tools_used=tools_used,
                    mode=self._mode,
                    rss_mb=get_process_rss_mb(),
                )
                await self._send_json(
                    {
                        "type": "assistant_done",
                        "task_id": self._telemetry.task_id,
                        "round_id": tid,
                        "turn_id": tid,
                        "text": reply_text,
                    }
                )
        except asyncio.CancelledError:
            producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer
            self._telemetry.record_round_summary(
                round_id=tid,
                user_text=user_text,
                assistant_text="".join(full_reply_parts).strip(),
                asr_ms=asr_ms,
                llm_ttft_ms=llm_ms,
                tts_ttfa_ms=tts_ms,
                e2e_ttfa_ms=total_ms,
                interrupted=True,
                tools_used=tools_used,
                mode=self._mode,
                rss_mb=get_process_rss_mb(),
            )
            raise
        except _UPSTREAM_ERRORS as exc:
            producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer
            self._telemetry.log_event("error", round_id=tid, stage="turn", message=str(exc))
            self._telemetry.record_round_summary(
                round_id=tid,
                user_text=user_text,
                assistant_text="".join(full_reply_parts).strip(),
                asr_ms=asr_ms,
                llm_ttft_ms=llm_ms,
                tts_ttfa_ms=tts_ms,
                e2e_ttfa_ms=total_ms,
                interrupted=False,
                tools_used=tools_used,
                mode=self._mode,
                rss_mb=get_process_rss_mb(),
                error=str(exc),
            )
            if tid == self._turn_id:
                await self._send_json({"type": "error", "message": str(exc)})
        finally:
            if tid == self._turn_id:
                await self._set_state("listening" if self._speech_active else "idle")

    async def close(self) -> None:
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._active_task
        self._telemetry.log_event("session_end", rss_mb=get_process_rss_mb())
        await self._toolbox.close()
        await self._asr.close()
        await self._llm.close()
        await self._tts.close()
