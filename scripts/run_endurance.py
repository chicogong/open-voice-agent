#!/usr/bin/env python3
"""Run bounded single-session endurance or multi-session concurrency gates and emit JSON evidence."""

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


@dataclass(frozen=True, slots=True)
class ConcurrencyReport:
    status: str
    sessions_requested: int
    sessions_completed: int
    rounds_per_session: int
    total_turns_completed: int
    cross_session_leaks: int
    peak_session_tasks: int
    leaked_session_tasks: tuple[str, ...]
    elapsed_seconds: float
    python: str
    platform: str


def _active_session_tasks() -> tuple[str, ...]:
    current = asyncio.current_task()
    return tuple(
        sorted(
            task.get_name()
            for task in asyncio.all_tasks()
            if task is not current and not task.done() and task.get_name().startswith("agent-session")
        )
    )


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

    leaked = _active_session_tasks()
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


async def run_concurrency(
    sessions: int = 50,
    rounds_per_session: int = 3,
) -> ConcurrencyReport:
    """Run a bounded multi-session fake-provider concurrency and task-growth gate."""
    if sessions <= 0:
        raise ValueError("sessions must be positive")
    if rounds_per_session <= 0:
        raise ValueError("rounds_per_session must be positive")

    started = time.perf_counter()
    peak_tasks = 0
    cross_session_leaks = 0

    async def run_one(session_index: int) -> int:
        nonlocal peak_tasks, cross_session_leaks
        session_id = f"concurrency-{session_index}"
        expected_reply = f"ack-{session_index}"

        async def emit(event: object) -> None:
            nonlocal cross_session_leaks
            event_session_id = getattr(event, "session_id", None)
            if event_session_id is not None and event_session_id != session_id:
                cross_session_leaks += 1

        session = AgentSession(session_id, llm=FakeLLM([expected_reply]), emit=emit)
        turns_done = 0
        await session.warmup()
        try:
            for round_index in range(rounds_per_session):
                turn_id = await session.start_turn(f"session {session_index} turn {round_index + 1}")
                active = len(_active_session_tasks())
                if active > peak_tasks:
                    peak_tasks = active
                reply = await session.wait_turn(turn_id)
                if reply != expected_reply:
                    raise RuntimeError(f"{session_id} turn {turn_id} returned {reply!r}, expected {expected_reply!r}")
                if turn_id != round_index + 1:
                    raise RuntimeError(f"{session_id} turn identity drifted at round {round_index + 1}: {turn_id}")
                turns_done += 1
        finally:
            await session.close()
        return turns_done

    results = await asyncio.gather(*(run_one(index) for index in range(sessions)))
    total_turns = sum(results)
    sessions_completed = sum(1 for turns in results if turns == rounds_per_session)
    leaked = _active_session_tasks()
    elapsed = time.perf_counter() - started

    passed = (
        sessions_completed == sessions
        and total_turns == sessions * rounds_per_session
        and cross_session_leaks == 0
        and not leaked
    )
    return ConcurrencyReport(
        status="PASS" if passed else "FAIL",
        sessions_requested=sessions,
        sessions_completed=sessions_completed,
        rounds_per_session=rounds_per_session,
        total_turns_completed=total_turns,
        cross_session_leaks=cross_session_leaks,
        peak_session_tasks=peak_tasks,
        leaked_session_tasks=leaked,
        elapsed_seconds=round(elapsed, 3),
        python=platform.python_version(),
        platform=platform.platform(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("endurance", "concurrency"), default="endurance")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--min-duration-seconds", type=float, default=0.0)
    parser.add_argument("--sessions", type=int, default=50)
    parser.add_argument("--rounds-per-session", type=int, default=3)
    args = parser.parse_args()
    try:
        if args.mode == "concurrency":
            report: EnduranceReport | ConcurrencyReport = asyncio.run(
                run_concurrency(args.sessions, args.rounds_per_session)
            )
        else:
            report = asyncio.run(run_endurance(args.rounds, args.min_duration_seconds))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    if report.status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
