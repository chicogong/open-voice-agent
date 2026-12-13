#!/usr/bin/env python3
"""Deterministic local turn-engine latency and scenario benchmark.

Runs 6 canonical voice turn-taking scenarios across LocalRuleTurnEngine and
(when available on PYTHONPATH) TurnPilotBridgeAdapter, reporting decision
outcomes and p50/p95/p99 evaluation latency in microseconds.
"""

from __future__ import annotations

import statistics
import time
from typing import Callable

from open_voice_agent.runtime.turn_bridge import (
    LocalRuleTurnEngine,
    TurnAction,
    TurnDecisionEngine,
    TurnPilotBridgeAdapter,
)


def _run_scenarios(factory: Callable[[], TurnDecisionEngine]) -> list[tuple[str, str, str]]:
    results: list[tuple[str, str, str]] = []

    # 1. Clean acoustic pause commit
    e = factory()
    e.begin_turn("bench", "r1", now_ms=0)
    e.on_vad(100, speech_active=True)
    e.on_transcript(400, "Explain prefix cache economics.", is_final=True)
    e.on_vad(500, speech_active=False)
    e.on_vad(1200, speech_active=False)
    d = e.evaluate(1200)
    results.append(("clean_pause_commit", d.action.value, d.reason))

    # 2. Short hesitation hold
    e = factory()
    e.begin_turn("bench", "r2", now_ms=0)
    e.on_vad(100, speech_active=True)
    e.on_transcript(350, "我想问一下关于", is_final=False)
    e.on_vad(400, speech_active=False)
    e.on_vad(620, speech_active=False)
    d = e.evaluate(620)
    results.append(("short_hesitation_hold", d.action.value, d.reason))

    # 3. Semantic fast commit
    e = factory()
    e.begin_turn("bench", "r3", now_ms=0)
    e.on_vad(100, speech_active=True)
    e.on_transcript(450, "明天上海天气怎么样？", is_final=True)
    e.on_vad(500, speech_active=False)
    e.on_semantic(560, complete_probability=0.94)
    e.on_vad(800, speech_active=False)
    d = e.evaluate(800)
    results.append(("semantic_fast_commit", d.action.value, d.reason))

    # 4. False interruption grace window
    e = factory()
    e.begin_turn("bench", "r4", now_ms=0)
    e.on_assistant_state(0, speaking=True)
    e.on_vad(100, speech_active=True)
    e.on_vad(220, speech_active=True)
    d = e.evaluate(220)
    results.append(("false_interruption_guard", d.action.value, d.reason))

    # 5. Sustained user barge-in
    e = factory()
    e.begin_turn("bench", "r5", now_ms=0)
    e.on_assistant_state(0, speaking=True)
    e.on_vad(100, speech_active=True)
    e.on_vad(450, speech_active=True)
    d = e.evaluate(450)
    results.append(("sustained_barge_in", d.action.value, d.reason))

    # 6. Backchannel suppression during playback
    e = factory()
    e.begin_turn("bench", "r6", now_ms=0)
    e.on_assistant_state(0, speaking=True)
    e.on_vad(100, speech_active=True)
    e.on_transcript(180, "嗯嗯", is_final=True)
    e.on_semantic(200, complete_probability=0.1, backchannel_probability=0.92)
    e.on_vad(240, speech_active=True)
    d = e.evaluate(240)
    results.append(("backchannel_suppression", d.action.value, d.reason))

    return results


def _measure_eval_us(factory: Callable[[], TurnDecisionEngine], iterations: int = 500) -> tuple[float, float, float]:
    e = factory()
    e.begin_turn("bench", "lat", now_ms=0)
    e.on_vad(100, speech_active=True)
    e.on_transcript(400, "Benchmark decision latency.", is_final=True)
    e.on_vad(500, speech_active=False)
    e.on_semantic(550, complete_probability=0.9)
    samples: list[float] = []
    for i in range(iterations):
        t0 = time.perf_counter_ns()
        e.evaluate(800 + i)
        samples.append((time.perf_counter_ns() - t0) / 1000.0)
    samples.sort()
    p50 = statistics.median(samples)
    p95 = samples[int(iterations * 0.95) - 1]
    p99 = samples[int(iterations * 0.99) - 1]
    return p50, p95, p99


def main() -> None:
    engines: list[tuple[str, Callable[[], TurnDecisionEngine]]] = [
        ("local-rule", LocalRuleTurnEngine),
    ]
    if TurnPilotBridgeAdapter.is_available():
        engines.append(("turnpilot", TurnPilotBridgeAdapter))

    for name, factory in engines:
        print(f"=== Engine: {name} ===")
        for scenario, action, reason in _run_scenarios(factory):
            print(f"  - {scenario:<26} -> {action:<12} ({reason})")
        p50, p95, p99 = _measure_eval_us(factory)
        print(f"  eval latency (500 iters): p50={p50:.2f}us  p95={p95:.2f}us  p99={p99:.2f}us\n")


if __name__ == "__main__":
    main()
