import asyncio
import sys
from pathlib import Path

import pytest

import open_voice_agent.cli as cli
import open_voice_agent.tts as tts_module
from open_voice_agent.cli import build_parser, main, parse_vad_model_spec, run_demo
from open_voice_agent.diagnostics import DoctorCheck, DoctorReport
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.transport.config import BrowserServerConfig


def test_build_parser_accepts_core_commands() -> None:
    assert build_parser().parse_args(["info"]).command == "info"
    assert build_parser().parse_args(["demo"]).command == "demo"
    assert build_parser().parse_args(["doctor", "--json"]).json is True
    assert build_parser().parse_args(["start"]).command == "start"
    quickstart_args = build_parser().parse_args(["quickstart", "--golden-run", "--json"])
    assert quickstart_args.command == "quickstart"
    assert quickstart_args.golden_run is True
    assert quickstart_args.json is True
    assert quickstart_args.timeout == 60.0
    browser_args = build_parser().parse_args(
        [
            "browser",
            "--mock",
            "--port",
            "9000",
            "--model",
            "model.onnx",
            "--asr",
            "--asr-model-dir",
            "asr-model",
            "--llm",
            "--llm-provider",
            "openai",
            "--llm-base-url",
            "https://api.example.com/v1",
            "--llm-api-key",
            "sk-test",
            "--llm-model",
            "local-model",
            "--tts",
            "--tts-model-dir",
            "tts-model",
            "--no-smart-turn",
        ]
    )
    assert browser_args.command == "browser"
    assert browser_args.mock is True
    assert browser_args.host == "127.0.0.1"
    assert browser_args.port == 9000
    assert browser_args.model == Path("model.onnx")
    assert browser_args.asr_model_dir == Path("asr-model")
    assert browser_args.asr is True
    assert browser_args.llm is True
    assert browser_args.llm_provider == "openai"
    assert browser_args.llm_base_url == "https://api.example.com/v1"
    assert browser_args.llm_api_key == "sk-test"
    assert browser_args.llm_model == "local-model"
    assert browser_args.tts is True
    assert browser_args.tts_model_dir == Path("tts-model")
    assert browser_args.smart_turn is False
    asr_args = build_parser().parse_args(
        ["asr", "validate", "sample.wav", "--model-dir", "asr-model", "--realtime"]
    )
    assert asr_args.asr_command == "validate"
    assert asr_args.model_dir == Path("asr-model")
    assert asr_args.provider == "x-asr"
    assert asr_args.realtime is True
    vad_args = build_parser().parse_args(["vad", "validate", "sample.wav", "--model", "model.onnx"])
    assert vad_args.command == "vad"
    assert vad_args.vad_command == "validate"
    compare_args = build_parser().parse_args(["vad", "compare", "sample.wav", "--model", "old=model.onnx"])
    assert compare_args.vad_command == "compare"
    assert compare_args.model == ["old=model.onnx"]
    benchmark_args = build_parser().parse_args(
        [
            "vad",
            "benchmark",
            "manifest.json",
            "--profile",
            "historical-base",
            "--output-dir",
            "reports",
        ]
    )
    assert benchmark_args.manifest == Path("manifest.json")
    assert benchmark_args.profile == "historical-base"
    assert benchmark_args.output_dir == Path("reports")
    replay_args = build_parser().parse_args(["replay", "check", "manifest.json"])
    assert replay_args.replay_command == "check"
    assert replay_args.manifest == Path("manifest.json")
    bench_args = build_parser().parse_args(
        ["bench", "--suite", "barge-in-stress", "--runs", "2", "--tts-mode", "streaming", "--json"]
    )
    assert bench_args.command == "bench"
    assert bench_args.suite == "barge-in-stress"
    assert bench_args.runs == 2
    assert bench_args.tts_mode == "streaming"
    assert bench_args.json is True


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
        "sent_frames": 1,
        "played_frames": 1,
        "stale_events": 0,
    }


def test_demo_command_prints_result(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["ova", "demo"])

    main()

    assert '"completed_round": "round-4"' in capsys.readouterr().out


def _doctor_report(*, ready: bool) -> DoctorReport:
    status = "pass" if ready else "fail"
    return DoctorReport(
        ready=ready,
        profile={"host": "127.0.0.1", "port": 8765},
        checks=(DoctorCheck("fixture", status, "test"),),
    )


def test_doctor_command_prints_machine_readable_report(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "run_local_doctor", lambda: _doctor_report(ready=True))
    monkeypatch.setattr(sys, "argv", ["ova", "doctor", "--json"])

    main()

    assert '"ready": true' in capsys.readouterr().out


def test_doctor_command_fails_when_required_check_is_missing(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "run_local_doctor", lambda: _doctor_report(ready=False))
    monkeypatch.setattr(sys, "argv", ["ova", "doctor"])

    with pytest.raises(SystemExit, match="1"):
        main()
    assert "NOT READY" in capsys.readouterr().out


def test_start_command_uses_one_fixed_full_pipeline(monkeypatch, capsys) -> None:
    calls: list[BrowserServerConfig] = []
    monkeypatch.setattr(cli, "run_local_doctor", lambda: _doctor_report(ready=True))
    monkeypatch.setattr(cli, "run_browser", calls.append)
    monkeypatch.setattr(sys, "argv", ["ova", "start"])

    main()

    assert calls == [
        BrowserServerConfig(
            host="127.0.0.1",
            port=8765,
            enable_asr=True,
            enable_llm=True,
            ollama_url="http://127.0.0.1:11434",
            llm_model="qwen3:4b-instruct",
            enable_tts=True,
            tts_speaker=30,
            tts_speed=1.0,
            smart_turn=True,
        )
    ]
    assert "Open http://127.0.0.1:8765" in capsys.readouterr().out


def test_start_command_refuses_an_incomplete_profile(monkeypatch) -> None:
    monkeypatch.setattr(cli, "run_local_doctor", lambda: _doctor_report(ready=False))
    monkeypatch.setattr(sys, "argv", ["ova", "start"])

    with pytest.raises(SystemExit, match="1"):
        main()


def test_quickstart_enforces_the_configured_warm_start_budget(monkeypatch) -> None:
    def timeout(**kwargs):
        assert kwargs["timeout"] == 0.001
        raise cli.subprocess.TimeoutExpired(["golden-worker"], kwargs["timeout"])

    monkeypatch.setattr(cli, "run_bounded_golden_worker", timeout)
    monkeypatch.setattr(
        sys,
        "argv",
        ["ova", "quickstart", "--golden-run", "--timeout", "0.001"],
    )

    with pytest.raises(SystemExit, match="Golden Run exceeded 0.001 seconds"):
        main()


def test_quickstart_forwards_the_bounded_worker_result(monkeypatch, capsys) -> None:
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        return '{"status":"PASS"}\n'

    monkeypatch.setenv("OVA_GOLDEN_RUN_WORKER", "1")
    monkeypatch.setattr(cli, "run_bounded_golden_worker", complete)
    monkeypatch.setattr(sys, "argv", ["ova", "quickstart", "--golden-run", "--json"])

    main()

    assert capsys.readouterr().out == '{"status":"PASS"}\n'
    assert calls[0]["timeout"] == 60.0


def test_bounded_worker_uses_an_internal_entry_point_and_process_group(monkeypatch, tmp_path) -> None:
    calls = []

    class CompletedWorker:
        returncode = 0

        def communicate(self, *, timeout):
            assert timeout == 3
            return '{"status":"PASS"}\n', ""

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return CompletedWorker()

    monkeypatch.setattr(cli.subprocess, "Popen", popen)

    payload = cli.run_bounded_golden_worker(
        audio_path=tmp_path / "input.wav",
        output_path=tmp_path / "output.wav",
        timeout=3,
    )

    assert payload == '{"status":"PASS"}\n'
    assert calls[0][0][1:3] == ["-m", "open_voice_agent._golden_worker"]
    if cli.os.name == "posix":
        assert calls[0][1]["start_new_session"] is True


def test_bounded_worker_timeout_terminates_its_process_tree(monkeypatch, tmp_path) -> None:
    terminated = []

    class TimedOutWorker:
        returncode = None

        def communicate(self, *, timeout):
            raise cli.subprocess.TimeoutExpired(["golden-worker"], timeout)

    worker = TimedOutWorker()
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *args, **kwargs: worker)
    monkeypatch.setattr(cli, "_terminate_worker_tree", lambda process: terminated.append(process))

    with pytest.raises(cli.subprocess.TimeoutExpired):
        cli.run_bounded_golden_worker(
            audio_path=tmp_path / "input.wav",
            output_path=tmp_path / "output.wav",
            timeout=0.001,
        )

    assert terminated == [worker]


def test_posix_worker_tree_cleanup_targets_the_worker_process_group(monkeypatch) -> None:
    signals = []

    class RunningWorker:
        pid = 4312

        def poll(self):
            return 0

        def wait(self, *, timeout=None):
            assert timeout == 2
            return 0

    monkeypatch.setattr(cli.os, "name", "posix")
    monkeypatch.setattr(cli.os, "killpg", lambda pid, sent_signal: signals.append((pid, sent_signal)))

    cli._terminate_worker_tree(RunningWorker())

    assert signals == [(4312, cli.signal.SIGTERM), (4312, cli.signal.SIGKILL)]


def test_browser_command_starts_local_server(monkeypatch) -> None:
    calls: list[BrowserServerConfig] = []
    monkeypatch.setattr(cli, "run_browser", calls.append)
    monkeypatch.setattr(sys, "argv", ["ova", "browser", "--host", "localhost", "--port", "9001"])

    main()

    assert calls == [BrowserServerConfig(host="localhost", port=9001, smart_turn=True)]


def test_browser_command_supports_openai_provider_and_no_smart_turn(monkeypatch) -> None:
    calls: list[BrowserServerConfig] = []
    monkeypatch.setattr(cli, "run_browser", calls.append)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ova",
            "browser",
            "--llm",
            "--llm-provider",
            "openai",
            "--llm-base-url",
            "https://api.deepseek.com/v1",
            "--llm-api-key",
            "sk-test",
            "--llm-model",
            "deepseek-chat",
            "--no-smart-turn",
        ],
    )

    main()

    assert calls == [
        BrowserServerConfig(
            enable_llm=True,
            llm_provider="openai",
            llm_base_url="https://api.deepseek.com/v1",
            llm_api_key="sk-test",
            llm_model="deepseek-chat",
            smart_turn=False,
        )
    ]


def test_browser_mock_command_selects_zero_download_mode(monkeypatch) -> None:
    calls: list[BrowserServerConfig] = []
    monkeypatch.setattr(cli, "run_browser", calls.append)
    monkeypatch.setattr(sys, "argv", ["ova", "browser", "--mock"])

    main()

    assert calls == [BrowserServerConfig(demo_mode=True, smart_turn=True)]


def test_browser_mock_rejects_real_provider_options(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ova", "browser", "--mock", "--llm"])

    with pytest.raises(SystemExit, match="cannot be combined"):
        main()


def test_bench_command_runs_mock_suite_and_writes_json_report(monkeypatch, capsys, tmp_path: Path) -> None:
    output = tmp_path / "bench.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ova",
            "bench",
            "--suite",
            "default",
            "--runs",
            "1",
            "--llm-chunk-delay-ms",
            "0",
            "--tts-frame-delay-ms",
            "0",
            "--json",
            "--output",
            str(output),
        ],
    )

    main()

    stdout = capsys.readouterr().out
    assert '"suite": "default"' in stdout
    assert '"passed": true' in stdout
    assert output.read_text(encoding="utf-8") == stdout


def test_asr_validate_command_prints_unicode_result(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "run_asr_validation", lambda wav, model, **kwargs: {"final_text": "你好"})
    monkeypatch.setattr(sys, "argv", ["ova", "asr", "validate", "sample.wav"])

    main()

    assert '"final_text": "你好"' in capsys.readouterr().out


def test_ffvoice_asr_validate_requires_model_path() -> None:
    with pytest.raises(ValueError, match="--model-path"):
        cli.run_asr_validation(Path("sample.wav"), None, provider_name="ffvoice-live")


def test_llm_validate_command_prints_stream_metrics(monkeypatch, capsys) -> None:
    async def validate(prompt, url, model):
        return {"model": model, "response": f"回答：{prompt}", "first_chunk_ms": 12.3}

    monkeypatch.setattr(cli, "run_llm_validation", validate)
    monkeypatch.setattr(sys, "argv", ["ova", "llm", "validate", "你好", "--model", "local"])

    main()

    output = capsys.readouterr().out
    assert '"model": "local"' in output
    assert '"response": "回答：你好"' in output


def test_tts_validate_command_prints_audio_metrics(monkeypatch, capsys) -> None:
    async def validate(text, model, speaker, speed, output):
        return {"speaker": speaker, "audio_ms": 800, "output": str(output), "text": text}

    monkeypatch.setattr(cli, "run_tts_validation", validate)
    monkeypatch.setattr(sys, "argv", ["ova", "tts", "validate", "你好", "--speaker", "45"])

    main()

    output = capsys.readouterr().out
    assert '"speaker": 45' in output
    assert '"audio_ms": 800' in output


def test_run_tts_validation_writes_streamed_pcm(monkeypatch, tmp_path: Path) -> None:
    class Provider:
        sample_rate = 24_000

        @classmethod
        def from_model_dir(cls, model, *, speaker_id, speed):
            assert model == tmp_path / "model"
            assert (speaker_id, speed) == (30, 1.0)
            return cls()

        async def synthesize(self, text, *, round_id):
            assert (text, round_id) == ("你好", "validation")
            yield AudioFrame(round_id=round_id, frame_id="one", payload=b"\x00\x00" * 24, duration_ms=1)

    monkeypatch.setattr(tts_module, "ensure_kokoro_model", lambda model: tmp_path / "model")
    monkeypatch.setattr(tts_module, "KokoroStreamingTts", Provider)
    output = tmp_path / "nested" / "speech.wav"

    result = asyncio.run(cli.run_tts_validation("你好", None, 30, 1.0, output))

    assert result["frames"] == 1
    assert result["audio_ms"] == 1
    assert result["first_audio_ms"] is not None
    assert output.is_file()


def test_tts_download_command_prints_model_path(monkeypatch, capsys, tmp_path: Path) -> None:
    expected = tmp_path / "model"
    monkeypatch.setattr(tts_module, "ensure_kokoro_model", lambda destination: expected)
    monkeypatch.setattr(sys, "argv", ["ova", "tts", "download"])

    main()

    assert capsys.readouterr().out.strip() == str(expected)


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


def test_vad_benchmark_command_prints_summary(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "run_vad_benchmark",
        lambda manifest, model, profile, output: {
            "corpus": {"name": manifest.stem},
            "summary": {"profile": profile},
            "output": str(output),
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["ova", "vad", "benchmark", "controls.json", "--output-dir", "reports"],
    )

    main()

    output = capsys.readouterr().out
    assert '"name": "controls"' in output
    assert '"profile": "responsive"' in output


def test_replay_check_command_prints_verification(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "run_replay_manifest_check",
        lambda manifest: {"corpus": {"name": manifest.stem}, "cases": 2, "verified": True},
    )
    monkeypatch.setattr(sys, "argv", ["ova", "replay", "check", "controls.json"])

    main()

    output = capsys.readouterr().out
    assert '"name": "controls"' in output
    assert '"verified": true' in output


def test_parse_vad_model_spec() -> None:
    assert parse_vad_model_spec("old=/tmp/old.onnx") == cli.VadModelSpec("old", Path("/tmp/old.onnx"))
    for invalid in ("missing-separator", "=missing-label", "missing-path="):
        with pytest.raises(ValueError, match="LABEL=PATH"):
            parse_vad_model_spec(invalid)
