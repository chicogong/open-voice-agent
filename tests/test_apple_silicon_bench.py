"""Unit tests for the offline Apple Silicon local voice stack benchmark script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def _load_bench_module() -> Any:
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_apple_silicon_voice_stack.py"
    spec = importlib.util.spec_from_file_location("benchmark_apple_silicon_voice_stack", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_offline_wav_roundtrip(tmp_path: Path) -> None:
    mod = _load_bench_module()
    out = tmp_path / "sample.wav"
    wav_path, dur_s = mod.generate_offline_wav_sample("你好世界", out, voice="Tingting")
    assert wav_path.exists()
    assert dur_s > 0.5
    pcm, sr, read_dur = mod.read_wav_pcm16_mono(wav_path)
    assert sr == 16_000
    assert len(pcm) > 0
    assert abs(read_dur - dur_s) < 0.05


def test_markdown_report_contains_stages() -> None:
    mod = _load_bench_module()
    hw = {"chip": "Apple M3 Pro", "memory_gb": 36.0, "cpu_count": 12, "python": "3.12.9"}
    rt = {"onnxruntime": True, "sherpa_onnx": True, "mlx": False}
    rows = [
        mod.StageResult(stage="vad", backend="silero-vad-onnx", status="ok", load_ms=12.0, first_output_ms=0.2, peak_rss_mb=48.0),
        mod.StageResult(stage="tts:kokoro_zh_6c", backend="kokoro-int8-onnx", status="ok", first_output_ms=1100.0, peak_rss_mb=320.0),
    ]
    md = mod.format_markdown_report(hw, rt, rows)
    assert "Apple M3 Pro" in md
    assert "silero-vad-onnx" in md
    assert "tts:kokoro_zh_6c" in md
    assert "Microphone: **disabled**" in md
