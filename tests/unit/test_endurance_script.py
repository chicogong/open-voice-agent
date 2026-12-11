import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest


def _load_script():
    path = Path(__file__).parents[2] / "scripts" / "run_endurance.py"
    spec = importlib.util.spec_from_file_location("run_endurance", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_endurance_script_completes_rounds_without_session_task_leaks() -> None:
    report = asyncio.run(_load_script().run_endurance(5, 0.0))

    assert report.status == "PASS"
    assert report.rounds_completed == 5
    assert report.leaked_session_tasks == ()


@pytest.mark.parametrize("rounds,duration", [(0, 0.0), (1, -1.0)])
def test_endurance_script_rejects_invalid_bounds(rounds: int, duration: float) -> None:
    with pytest.raises(ValueError):
        asyncio.run(_load_script().run_endurance(rounds, duration))


def test_concurrency_gate_runs_50_sessions_without_cross_talk_or_task_leaks() -> None:
    report = asyncio.run(_load_script().run_concurrency(sessions=50, rounds_per_session=3))

    assert report.status == "PASS"
    assert report.sessions_completed == 50
    assert report.total_turns_completed == 150
    assert report.cross_session_leaks == 0
    assert report.leaked_session_tasks == ()


@pytest.mark.parametrize("sessions,rounds_per_session", [(0, 1), (1, 0), (-5, 2)])
def test_concurrency_gate_rejects_invalid_bounds(sessions: int, rounds_per_session: int) -> None:
    with pytest.raises(ValueError):
        asyncio.run(_load_script().run_concurrency(sessions, rounds_per_session))
