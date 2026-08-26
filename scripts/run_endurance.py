#!/usr/bin/env python3
"""Run one bounded single-session endurance gate and emit JSON evidence."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
from dataclasses import asdict, dataclass

from open_voice_agent.runtime import AgentSession
from open_voice_agent.testing import FakeLLM


@dataclass(frozen=True, slots=True)
class EnduranceReport:
    status: str
    rounds_requested: int
    rounds_completed: int
    min_duration_seconds: float
    elapsed_seconds: float
    leaked_session_tasks: tuple[str, ...]
    python: str
    platform: str


async def run_endurance(rounds: int, min_duration_seconds: float) -> EnduranceReport:
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    if min_duration_seconds < 0:
        raise ValueError("min_duration_seconds must not be negative")

    async def emit(_: object) -> None:
        pass

    session = AgentSession("endurance", llm=FakeLLM(["done"]), emit=emit)
    started = time.perf_counter()
    completed = 0
    await session.warmup()
    try:
        spacing = min_duration_seconds / rounds
        for index in range(rounds):
            deadline = started + index * spacing
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                await asyncio.sleep(remaining)
            turn_id = await session.start_turn(f"endurance turn {index + 1}")
            if await session.wait_turn(turn_id) != "done":
                raise RuntimeError(f"turn {turn_id} returned an unexpected response")
            if turn_id != index + 1:
                raise RuntimeError(f"turn identity drifted at round {index + 1}: {turn_id}")
            completed += 1

        remaining = started + min_duration_seconds - time.perf_counter()
        if remaining > 0:
            await asyncio.sleep(remaining)
    finally:
        await session.close()

    leaked = tuple(
        sorted(
            task.get_name()
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task()
            and not task.done()
            and task.get_name().startswith("agent-session")
        )
    )
    elapsed = time.perf_counter() - started
    return EnduranceReport(
        status="PASS" if completed == rounds and not leaked else "FAIL",
        rounds_requested=rounds,
        rounds_completed=completed,
        min_duration_seconds=min_duration_seconds,
        elapsed_seconds=round(elapsed, 3),
        leaked_session_tasks=leaked,
        python=platform.python_version(),
        platform=platform.platform(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--min-duration-seconds", type=float, default=0.0)
    args = parser.parse_args()
    try:
        report = asyncio.run(run_endurance(args.rounds, args.min_duration_seconds))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    if report.status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
