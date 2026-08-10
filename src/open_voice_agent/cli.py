"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from open_voice_agent import __version__
from open_voice_agent.runtime.events import RoundState
from open_voice_agent.runtime.session import SessionRuntime
from open_voice_agent.testing import CollectingAudioSink, FakeASR, FakeLLM, FakeTTS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ova", description="Open Voice Agent development tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("info", help="show the local runtime status")
    subparsers.add_parser("demo", help="run the deterministic interruption demo")
    return parser


async def run_demo() -> dict[str, Any]:
    """Interrupt three rounds, then prove a fourth can complete cleanly."""
    llm = FakeLLM(["The fourth ", "round is clean."], delay_s=0.02)
    sink = CollectingAudioSink()
    runtime = SessionRuntime(
        "demo-session",
        asr=FakeASR("continue"),
        llm=llm,
        tts=FakeTTS(duration_ms=120),
        audio_sink=sink,
    )

    interrupted: list[str] = []
    for index in range(1, 4):
        round_id = f"round-{index}"
        task = runtime.start_round(round_id, b"demo-pcm")
        while runtime.controller.active_round is not None:
            if runtime.controller.active_round.state is RoundState.THINKING:
                break
            await asyncio.sleep(0)
        await runtime.interrupt_active(reason="demo_barge_in")
        try:
            await task
        except asyncio.CancelledError:
            pass
        interrupted.append(round_id)

    llm.delay_s = 0
    result = await runtime.start_round("round-4", b"demo-pcm")
    for frame in sink.frames:
        runtime.acknowledge_played(frame.round_id, frame.frame_id)
    playback = runtime.playback.snapshot("round-4")
    return {
        "interrupted_rounds": interrupted,
        "completed_round": result.round_id,
        "response_text": result.response_text,
        "sent_frames": playback.sent_frames,
        "played_frames": playback.played_frames,
        "stale_events": runtime.controller.stale_event_count,
    }


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "info":
        print(f"Open Voice Agent {__version__} — v0.1 Correct Turns")
    elif args.command == "demo":
        print(json.dumps(asyncio.run(run_demo()), indent=2))
