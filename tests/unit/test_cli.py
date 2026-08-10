import sys

from open_voice_agent.cli import build_parser, main


def test_build_parser_accepts_info() -> None:
    assert build_parser().parse_args(["info"]).command == "info"


def test_info_command_prints_version(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["ova", "info"])

    main()

    assert "Open Voice Agent 0.1.0.dev0" in capsys.readouterr().out

