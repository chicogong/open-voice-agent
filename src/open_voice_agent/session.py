"""Minimal, rock-solid streaming voice session: VAD -> ASR -> LLM -> TTS + instant barge-in."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import struct
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal

import aiohttp

from .asr import StreamingAsr
from .config import PERSONA_PRESETS, VOICE_PRESETS, VoiceConfig
from .llm import SentenceChunker, StreamingLlm
from .tts import StreamingTts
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
    """Single-session streaming orchestrator with turn-id audio gating and instant barge-in."""

    def __init__(
        self,
        config: VoiceConfig,
        send_json: SendJsonFn,
        send_bytes: SendBytesFn,
        *,
        vad: SileroVad | None = None,
        asr: StreamingAsr | None = None,
        llm: StreamingLlm | None = None,
        tts: StreamingTts | None = None,
    ) -> None:
        self.config = config
        self._send_json = send_json
        self._send_bytes = send_bytes

        self._vad = vad or SileroVad(
            config.vad_model_path,
            threshold=config.vad_threshold,
            silence_ms=config.silence_ms,
            min_speech_ms=config.min_speech_ms,
            pre_roll_ms=config.pre_roll_ms,
        )
        self._asr = asr or StreamingAsr(
            config.asr_url,
            finish_timeout_s=config.asr_finish_timeout_s,
            on_partial=self._on_asr_partial,
        )
        self._llm = llm or StreamingLlm(
            config.llm_base_url,
            config.llm_model,
            config.llm_api_key,
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
        )
        self._tts = tts or StreamingTts(
            config.tts_url,
            voice=config.tts_voice,
            sample_rate=config.tts_sample_rate,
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

    async def start(self) -> None:
        warmup = getattr(self._tts, "warmup", None)
        if callable(warmup):
            with contextlib.suppress(Exception):
                await warmup()
        await self._send_json(
            {
                "type": "ready",
                "sample_rate": self.config.tts_sample_rate,
                "model": self.config.llm_model,
                "voice": self.config.tts_voice,
                "persona": self.config.persona,
                "silence_ms": self.config.silence_ms,
                "voices": VOICE_PRESETS,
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
        await self._send_json(
            {"type": "transcript", "role": "user", "text": text, "final": False}
        )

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

    async def interrupt(self) -> None:
        """Immediately cancel active generation/TTS and advance turn_id so browser flushes audio."""
        self._turn_id += 1
        self._playback_until = 0.0
        task = self._active_task
        self._active_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await self._send_json({"type": "interrupt", "turn_id": self._turn_id})
        if self._state in {"thinking", "speaking"}:
            await self._set_state("listening" if self._speech_active else "idle")

    async def clear_history(self) -> None:
        await self.interrupt()
        self._history.clear()
        self._welcomed = False
        await self._send_json({"type": "cleared"})

    async def update_config(
        self,
        *,
        voice: str | None = None,
        persona: str | None = None,
        silence_ms: int | None = None,
    ) -> None:
        """Apply live session-level tuning (voice, persona, endpointing) without restarting."""
        if voice is not None:
            self.config.tts_voice = voice.strip()
            setter = getattr(self._tts, "set_voice", None)
            if callable(setter):
                setter(self.config.tts_voice)

        if persona is not None and persona in PERSONA_PRESETS and persona != self.config.persona:
            preset = PERSONA_PRESETS[persona]
            self.config.persona = persona
            self.config.system_prompt = preset["prompt"]
            self.config.welcome_message = preset["welcome"]
            self._history.clear()
            self._welcomed = False

        if silence_ms is not None:
            clamped = max(160, min(1000, int(silence_ms)))
            self.config.silence_ms = clamped
            self.config.fast_silence_ms = max(160, clamped - 100)
            self.config.hold_silence_ms = min(700, clamped + 180)
            self._vad.set_silence_ms(clamped)

        await self._send_json(
            {
                "type": "config_updated",
                "voice": self.config.tts_voice,
                "persona": self.config.persona,
                "silence_ms": self.config.silence_ms,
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
        self._active_task = asyncio.create_task(self._run_welcome(tid, greeting))

    async def _run_welcome(self, tid: int, greeting: str) -> None:
        async def _single_clause() -> AsyncIterator[str]:
            yield greeting

        header = struct.pack("<I", tid)
        sent_first_audio = False
        try:
            await self._send_json({"type": "assistant_delta", "turn_id": tid, "delta": greeting})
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
                await self._send_json({"type": "assistant_done", "turn_id": tid, "text": greeting})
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
        dur = len(pcm_bytes) / 2.0 / float(self.config.tts_sample_rate)
        now = time.perf_counter()
        self._playback_until = max(self._playback_until, now) + dur

    async def handle_audio(self, pcm_16k: bytes) -> None:
        """Process incoming 16 kHz PCM16LE mic frames through VAD -> Streaming ASR."""
        silence_override = self._resolve_silence_frames() if self._speech_active else None
        events = self._vad.process(pcm_16k, silence_frames_override=silence_override)
        for ev in events:
            # Instant barge-in while a turn is actively generating or speaking.
            # Check _has_active_turn() instead of _state so speech_start never masks frame 2..N.
            if self._is_ai_busy():
                if ev.kind in {"speech_start", "speech_chunk"} and ev.prob >= self.config.vad_threshold:
                    self._barge_in_streak += 1
                    if self._barge_in_streak >= self.config.barge_in_frames:
                        self._barge_in_streak = 0
                        await self.interrupt()
                else:
                    self._barge_in_streak = 0

            if ev.kind == "speech_start":
                self._speech_active = True
                self._latest_asr_partial = ""
                if not self._has_active_turn():
                    await self._set_state("listening")
                try:
                    await self._asr.send_audio(ev.pcm)
                except _UPSTREAM_ERRORS as exc:
                    await self._send_json({"type": "error", "message": f"ASR 连接失败: {exc}"})

            elif ev.kind == "speech_chunk":
                try:
                    await self._asr.send_audio(ev.pcm)
                except _UPSTREAM_ERRORS as exc:
                    await self._send_json({"type": "error", "message": f"ASR 发送失败: {exc}"})

            elif ev.kind == "speech_abort":
                self._speech_active = False
                self._barge_in_streak = 0
                self._latest_asr_partial = ""
                await self._asr.reset()
                if not self._has_active_turn():
                    await self._set_state("idle")

            elif ev.kind == "speech_end":
                self._speech_active = False
                self._barge_in_streak = 0
                self._latest_asr_partial = ""
                try:
                    await self._asr.send_audio(ev.pcm)
                    t_speech_end = time.perf_counter()
                    transcript = (await self._asr.finish()).strip()
                    await self._asr.reset()
                    t_asr_done = time.perf_counter()
                except _UPSTREAM_ERRORS as exc:
                    await self._asr.reset()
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
        await self.interrupt()
        await self._start_turn(cleaned, asr_ms=0.0, t_origin=time.perf_counter())

    async def _start_turn(self, user_text: str, *, asr_ms: float, t_origin: float) -> None:
        if self._is_ai_busy():
            await self.interrupt()

        self._turn_id += 1
        tid = self._turn_id
        await self._send_json(
            {"type": "transcript", "role": "user", "text": user_text, "final": True, "turn_id": tid}
        )
        await self._set_state("thinking")

        self._active_task = asyncio.create_task(
            self._run_turn(tid, user_text, asr_ms=asr_ms, t_origin=t_origin)
        )

    async def _run_turn(self, tid: int, user_text: str, *, asr_ms: float, t_origin: float) -> None:
        messages = [{"role": "system", "content": self.config.system_prompt}]
        messages.extend(self._history[-(self.config.max_history_turns * 2) :])
        messages.append({"role": "user", "content": user_text})

        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        full_reply_parts: list[str] = []
        t_llm_start = time.perf_counter()
        t_llm_first: float | None = None
        t_first_clause: float | None = None

        async def _llm_producer() -> None:
            nonlocal t_llm_first, t_first_clause
            chunker = SentenceChunker()
            try:
                async for delta in self._llm.stream_chat(messages):
                    if tid != self._turn_id:
                        return
                    if t_llm_first is None:
                        t_llm_first = time.perf_counter()
                    full_reply_parts.append(delta)
                    await self._send_json(
                        {"type": "assistant_delta", "turn_id": tid, "delta": delta}
                    )
                    for clause in chunker.feed(delta):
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
            async for pcm_chunk in self._tts.synthesize_stream(f"turn-{tid}", _clause_iter()):
                if tid != self._turn_id:
                    break
                if not sent_first_audio:
                    sent_first_audio = True
                    now = time.perf_counter()
                    llm_ms = round(((t_llm_first or now) - t_llm_start) * 1000.0, 1)
                    tts_ms = round((now - (t_first_clause or t_llm_start)) * 1000.0, 1)
                    total_ms = round((now - t_origin) * 1000.0, 1)
                    await self._set_state("speaking")
                    await self._send_json(
                        {
                            "type": "latency",
                            "turn_id": tid,
                            "asr_ms": asr_ms,
                            "llm_ms": llm_ms,
                            "tts_ms": tts_ms,
                            "total_ms": total_ms,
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
                await self._send_json(
                    {"type": "assistant_done", "turn_id": tid, "text": reply_text}
                )
        except asyncio.CancelledError:
            producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer
            raise
        except _UPSTREAM_ERRORS as exc:
            producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer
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
        await self._asr.close()
        await self._llm.close()
        await self._tts.close()
