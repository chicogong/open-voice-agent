import asyncio
import sys

from open_voice_agent.cli import build_parser, main, run_demo


def test_build_parser_accepts_info() -> None:
    assert build_parser().parse_args(["info"]).command == "info"
    assert build_parser().parse_args(["demo"]).command == "demo"


def test_info_command_prints_version(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["ova", "info"])

    main()

    assert "Open Voice Agent 0.1.0.dev0" in capsys.readouterr().out


def test_demo_completes_fourth_round_without_cross_round_audio() -> None:
    result = asyncio.run(run_demo())

    assert result == {
        "interrupted_rounds": ["round-1", "round-2", "round-3"],
        "completed_round": "round-4",
        "response_text": "The fourth round is clean.",
        "sent_frames": 2,
        "played_frames": 2,
        "stale_events": 0,
    }


def test_demo_command_prints_result(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["ova", "demo"])

    main()

    assert '"completed_round": "round-4"' in capsys.readouterr().out
