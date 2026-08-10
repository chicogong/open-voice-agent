"""Round-scoped ownership and cancellation of asynchronous work."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CancellationReport:
    requested: int
    completed: int
    pending: int


class CancellationScope:
    """Own tasks for one round without affecting session-level work."""

    def __init__(self, round_id: str) -> None:
        if not round_id:
            raise ValueError("round_id must not be empty")
        self.round_id = round_id
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    @property
    def task_count(self) -> int:
        return sum(not task.done() for task in self._tasks)

    def add(self, task: asyncio.Task[Any]) -> None:
        if self._closed:
            raise RuntimeError("cancellation scope is closed")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def cancel(self, *, timeout_s: float = 1.0) -> CancellationReport:
        if timeout_s < 0:
            raise ValueError("timeout_s must not be negative")

        self._closed = True
        tasks = {task for task in self._tasks if not task.done()}
        for task in tasks:
            task.cancel()
        if not tasks:
            return CancellationReport(requested=0, completed=0, pending=0)

        done, pending = await asyncio.wait(tasks, timeout=timeout_s)
        for task in pending:
            task.cancel()
        return CancellationReport(requested=len(tasks), completed=len(done), pending=len(pending))

