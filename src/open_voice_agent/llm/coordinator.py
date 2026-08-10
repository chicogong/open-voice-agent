"""Per-connection LLM task ownership and stale-output rejection."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.playback import PlaybackLedger, PlaybackSnapshot
from open_voice_agent.runtime.providers import LLMProvider, TTSProvider
from open_voice_agent.tts.sentences import SentenceBuffer

TurnEmitter = Callable[[dict[str, object]], Awaitable[None]]
AudioEmitter = Callable[[AudioFrame], Awaitable[None]]


class StreamingTurnCoordinator:
    """Allow one generation at a time and make interruption deterministic."""

    def __init__(
        self,
        provider: LLMProvider,
        emit: TurnEmitter,
        *,
        tts_provider: TTSProvider | None = None,
        emit_audio: AudioEmitter | None = None,
    ) -> None:
        if (tts_provider is None) != (emit_audio is None):
            raise ValueError("tts_provider and emit_audio must be configured together")
        self._provider = provider
        self._emit = emit
        self._tts_provider = tts_provider
        self._emit_audio = emit_audio
        self._generation = 0
        self._task: asyncio.Task[None] | None = None
        self.playback = PlaybackLedger()

    @property
    def active_turn_id(self) -> int | None:
        if self._task is None or self._task.done():
            return None
        return self._generation

    async def start(self, transcript: str) -> int:
        await self.interrupt()
        self._generation += 1
        turn_id = self._generation
        self._task = asyncio.create_task(self._run(turn_id, transcript), name=f"browser-llm:{turn_id}")
        return turn_id

    async def interrupt(self) -> int | None:
        task = self._task
        if task is None or task.done():
            return None
        turn_id = self._generation
        self._generation += 1
        self.playback.interrupt(self._round_id(turn_id))
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self._task = None
        return turn_id

    async def close(self) -> None:
        await self.interrupt()

    async def acknowledge_played(self, turn_id: int, frame_id: str) -> PlaybackSnapshot:
        snapshot = self.playback.acknowledge_played(self._round_id(turn_id), frame_id)
        await self._emit(self._playback_message(turn_id, snapshot))
        return snapshot

    async def _run(self, turn_id: int, transcript: str) -> None:
        text = ""
        sentence_buffer = SentenceBuffer()
        sentence_queue: asyncio.Queue[str | None] | None = None
        tts_task: asyncio.Task[None] | None = None
        if self._tts_provider is not None:
            sentence_queue = asyncio.Queue()
            tts_task = asyncio.create_task(self._run_tts(turn_id, sentence_queue), name=f"browser-tts:{turn_id}")
        try:
            await self._emit({"type": "assistant", "turn_id": turn_id, "delta": "", "text": "", "is_final": False})
            async for chunk in self._provider.stream(transcript):
                if turn_id != self._generation:
                    return
                text += chunk
                await self._emit(
                    {"type": "assistant", "turn_id": turn_id, "delta": chunk, "text": text, "is_final": False}
                )
                if sentence_queue is not None:
                    for sentence in sentence_buffer.push(chunk):
                        await sentence_queue.put(sentence)
            if turn_id == self._generation:
                if sentence_queue is not None:
                    tail = sentence_buffer.flush()
                    if tail is not None:
                        await sentence_queue.put(tail)
                    await sentence_queue.put(None)
                await self._emit({"type": "assistant", "turn_id": turn_id, "delta": "", "text": text, "is_final": True})
                if tts_task is not None:
                    await tts_task
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if turn_id == self._generation:
                await self._emit({"type": "error", "stage": "llm", "message": str(error)})
        finally:
            if tts_task is not None and not tts_task.done():
                tts_task.cancel()
                try:
                    await tts_task
                except asyncio.CancelledError:
                    pass
            current = asyncio.current_task()
            if turn_id == self._generation and self._task is current:
                self._task = None

    async def _run_tts(self, turn_id: int, queue: asyncio.Queue[str | None]) -> None:
        if self._tts_provider is None or self._emit_audio is None:
            return
        round_id = self._round_id(turn_id)
        try:
            while True:
                sentence = await queue.get()
                if sentence is None:
                    return
                async for frame in self._tts_provider.synthesize(sentence, round_id=round_id):
                    if turn_id != self._generation:
                        return
                    self.playback.record_generated(frame)
                    await self._emit_audio(frame)
                    self.playback.record_sent(round_id, frame.frame_id)
                    await self._emit(self._playback_message(turn_id, self.playback.snapshot(round_id)))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if turn_id == self._generation:
                await self._emit({"type": "error", "stage": "tts", "message": str(error)})

    @staticmethod
    def _round_id(turn_id: int) -> str:
        return f"browser-turn-{turn_id}"

    @staticmethod
    def _playback_message(turn_id: int, snapshot: PlaybackSnapshot) -> dict[str, object]:
        return {
            "type": "playback_state",
            "turn_id": turn_id,
            "generated_ms": snapshot.generated_ms,
            "sent_ms": snapshot.sent_ms,
            "played_ms": snapshot.played_ms,
            "generated_frames": snapshot.generated_frames,
            "sent_frames": snapshot.sent_frames,
            "played_frames": snapshot.played_frames,
            "played_text": snapshot.played_text,
            "interrupted": snapshot.interrupted,
        }
