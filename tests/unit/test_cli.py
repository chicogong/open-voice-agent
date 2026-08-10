import asyncio
import sys
from pathlib import Path

import pytest

import open_voice_agent.cli as cli
from open_voice_agent.cli import build_parser, main, parse_vad_model_spec, run_demo


def test_build_parser_accepts_info() -> None:
    assert build_parser().parse_args(["info"]).command == "info"
    assert build_parser().parse_args(["demo"]).command == "demo"
    browser_args = build_parser().parse_args(
        [
            "browser",
            "--port",
            "9000",
            "--model",
            "model.onnx",
            "--asr",
            "--asr-model-dir",
            "asr-model",
            "--llm",
            "--llm-model",
            "local-model",
        ]
    )
    assert browser_args.command == "browser"
    assert browser_args.host == "127.0.0.1"
    assert browser_args.port == 9000
    assert browser_args.model == Path("model.onnx")
    assert browser_args.asr_model_dir == Path("asr-model")
    assert browser_args.asr is True
    assert browser_args.llm is True
    assert browser_args.llm_model == "local-model"
    asr_args = build_parser().parse_args(["asr", "validate", "sample.wav", "--model-dir", "asr-model"])
    assert asr_args.asr_command == "validate"
    assert asr_args.model_dir == Path("asr-model")
    vad_args = build_parser().parse_args(["vad", "validate", "sample.wav", "--model", "model.onnx"])
    assert vad_args.command == "vad"
    assert vad_args.vad_command == "validate"
    compare_args = build_parser().parse_args(["vad", "compare", "sample.wav", "--model", "old=model.onnx"])
    assert compare_args.vad_command == "compare"
    assert compare_args.model == ["old=model.onnx"]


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


def test_browser_command_starts_local_server(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        cli,
        "run_browser",
        lambda host, port, model, asr_model, enable_asr, enable_llm, ollama_url, llm_model: calls.append(
            (host, port, model, asr_model, enable_asr, enable_llm, ollama_url, llm_model)
        ),
    )
    monkeypatch.setattr(sys, "argv", ["ova", "browser", "--host", "localhost", "--port", "9001"])

    main()

    assert calls == [("localhost", 9001, None, None, False, False, "http://127.0.0.1:11434", "qwen3:4b-instruct")]


def test_asr_validate_command_prints_unicode_result(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "run_asr_validation", lambda wav, model: {"final_text": "你好"})
    monkeypatch.setattr(sys, "argv", ["ova", "asr", "validate", "sample.wav"])

    main()

    assert '"final_text": "你好"' in capsys.readouterr().out


def test_llm_validate_command_prints_stream_metrics(monkeypatch, capsys) -> None:
    async def validate(prompt, url, model):
        return {"model": model, "response": f"回答：{prompt}", "first_chunk_ms": 12.3}

    monkeypatch.setattr(cli, "run_llm_validation", validate)
    monkeypatch.setattr(sys, "argv", ["ova", "llm", "validate", "你好", "--model", "local"])

    main()

    output = capsys.readouterr().out
    assert '"model": "local"' in output
    assert '"response": "回答：你好"' in output


def test_vad_download_command_prints_verified_path(monkeypatch, capsys) -> None:
    expected = Path("/tmp/model.onnx")
    monkeypatch.setattr(cli, "ensure_silero_model", lambda destination: expected)
    monkeypatch.setattr(sys, "argv", ["ova", "vad", "download", "--destination", str(expected)])

    main()

    assert capsys.readouterr().out.strip() == str(expected)


def test_vad_validate_command_prints_report(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "run_vad_validation", lambda wav, model: {"processed_frames": 10})
    monkeypatch.setattr(sys, "argv", ["ova", "vad", "validate", "sample.wav", "--model", "model.onnx"])

    main()

    assert '"processed_frames": 10' in capsys.readouterr().out


def test_vad_compare_command_prints_results(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "run_vad_comparison", lambda wav, models: [{"profile": "responsive"}])
    monkeypatch.setattr(sys, "argv", ["ova", "vad", "compare", "sample.wav"])

    main()

    assert '"profile": "responsive"' in capsys.readouterr().out


def test_parse_vad_model_spec() -> None:
    assert parse_vad_model_spec("old=/tmp/old.onnx") == cli.VadModelSpec("old", Path("/tmp/old.onnx"))
    for invalid in ("missing-separator", "=missing-label", "missing-path="):
        with pytest.raises(ValueError, match="LABEL=PATH"):
            parse_vad_model_spec(invalid)
