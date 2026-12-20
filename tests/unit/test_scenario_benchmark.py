from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from open_voice_agent.evaluation import (
    ScenarioBenchmarkConfig,
    format_benchmark_markdown,
    run_scenario_benchmark,
)


def test_scenario_benchmark_runs_all_builtin_suites_and_tts_modes() -> None:
    async def scenario() -> None:
        for suite in ("default", "barge-in-stress", "fault-injection"):
            for tts_mode in ("sentence", "streaming"):
                summary = await run_scenario_benchmark(
                    ScenarioBenchmarkConfig(
                        suite=suite,  # type: ignore[arg-type]
                        runs=2,
                        tts_mode=tts_mode,  # type: ignore[arg-type]
                        llm_chunk_delay_ms=4,
                        tts_frame_delay_ms=10,
                    )
                )
                assert summary.passed is True, summary.failures
                assert summary.stale_events_total == 0
                assert summary.backchannel_false_interrupt_rate == 0.0
                assert summary.echo_false_interrupt_rate == 0.0
                assert summary.history_reconciliation_rate == 1.0
                assert summary.cancel_latency.p50_ms is not None
                assert summary.first_audio_latency.p50_ms is not None
                markdown = format_benchmark_markdown(summary)
                assert "PASS" in markdown
                assert f"`{suite}`" in markdown

    asyncio.run(scenario())


def test_cli_bench_outputs_valid_json_and_writes_report_file(tmp_path: Path) -> None:
    output_file = tmp_path / "bench-report.json"
    env = dict(os.environ)
    src_path = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "open_voice_agent.cli",
            "bench",
            "--suite",
            "default",
            "--runs",
            "2",
            "--tts-mode",
            "streaming",
            "--llm-chunk-delay-ms",
            "1",
            "--tts-frame-delay-ms",
            "2",
            "--json",
            "--output",
            str(output_file),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    assert payload["suite"] == "default"
    assert payload["tts_mode"] == "streaming"
    assert payload["stale_events_total"] == 0
    assert payload["history_reconciliation_rate"] == 1.0
    assert output_file.is_file()
    assert json.loads(output_file.read_text(encoding="utf-8"))["passed"] is True
