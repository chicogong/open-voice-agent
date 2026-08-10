"""Per-connection LLM task ownership and stale-output rejection."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from open_voice_agent.runtime.providers import LLMProvider

TurnEmitter = Callable[[dict[str, object]], Awaitable[None]]


class StreamingTurnCoordinator:
    """Allow one generation at a time and make interruption deterministic."""

    def __init__(self, provider: LLMProvider, emit: TurnEmitter) -> None:
        self._provider = provider
        self._emit = emit
        self._generation = 0
        self._task: asyncio.Task[None] | None = None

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
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self._task = None
        return turn_id

    async def close(self) -> None:
        await self.interrupt()

    async def _run(self, turn_id: int, transcript: str) -> None:
        text = ""
        try:
            await self._emit({"type": "assistant", "turn_id": turn_id, "delta": "", "text": "", "is_final": False})
            async for chunk in self._provider.stream(transcript):
                if turn_id != self._generation:
                    return
                text += chunk
                await self._emit(
                    {"type": "assistant", "turn_id": turn_id, "delta": chunk, "text": text, "is_final": False}
                )
            if turn_id == self._generation:
                await self._emit({"type": "assistant", "turn_id": turn_id, "delta": "", "text": text, "is_final": True})
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if turn_id == self._generation:
                await self._emit({"type": "error", "stage": "llm", "message": str(error)})
        finally:
            current = asyncio.current_task()
            if turn_id == self._generation and self._task is current:
                self._task = None
