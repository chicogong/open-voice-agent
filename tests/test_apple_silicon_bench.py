"""Unit tests for the offline Apple Silicon local voice stack benchmark script."""

from __future__ import annotations

import importlib.util
import sys
import types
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


def test_silero_vad_v5_uses_576_sample_context_window(tmp_path: Path) -> None:
    import numpy as np

    mod = _load_bench_module()
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "silero_vad.onnx").write_bytes(b"fake")

    # 3 frames of 512 samples @ 16 kHz with distinct values per frame
    f1 = np.full(512, 1000, dtype=np.int16)
    f2 = np.full(512, 2000, dtype=np.int16)
    f3 = np.full(512, 3000, dtype=np.int16)
    wav_path = mod.write_wav_pcm16_mono(tmp_path / "test.wav", np.concatenate([f1, f2, f3]).tobytes(), 16_000)

    seen_inputs: list[np.ndarray] = []

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSession:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput("input"), _FakeInput("state"), _FakeInput("sr")]

        def run(self, _out: Any, feeds: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            seen_inputs.append(np.array(feeds["input"], copy=True))
            return np.array([[0.8]], dtype=np.float32), feeds["state"]

    fake_ort = types.SimpleNamespace(SessionOptions=lambda: types.SimpleNamespace(), InferenceSession=_FakeSession)
    old_ort = sys.modules.get("onnxruntime")
    old_has = mod._has_module
    try:
        sys.modules["onnxruntime"] = fake_ort  # type: ignore[assignment]
        mod._has_module = lambda name: True if name in {"onnxruntime", "numpy"} else old_has(name)
        res = mod.bench_silero_vad(models_dir, wav_path)
    finally:
        mod._has_module = old_has
        if old_ort is None:
            sys.modules.pop("onnxruntime", None)
        else:
            sys.modules["onnxruntime"] = old_ort

    assert res.status == "ok"
    assert "window=576" in res.detail
    assert len(seen_inputs) == 3
    assert all(arr.shape == (1, 576) for arr in seen_inputs)
    # Frame 1 has zero context; Frame 2 carries Frame 1 tail into [:64]
    assert np.allclose(seen_inputs[0][0, :64], 0.0)
    assert np.allclose(seen_inputs[1][0, :64], seen_inputs[0][0, 512:])
    assert np.allclose(seen_inputs[2][0, :64], seen_inputs[1][0, 512:])


def test_subprocess_peak_rss_measures_child_not_parent() -> None:
    mod = _load_bench_module()
    rc, child_rss = mod._run_subprocess_with_peak_rss([sys.executable, "-c", "pass"])
    assert rc == 0
    if hasattr(sys, "platform") and sys.platform == "darwin":
        assert child_rss is not None and child_rss > 0.0


def test_bench_mlx_tts_measures_streaming_first_chunk() -> None:
    import numpy as np

    mod = _load_bench_module()

    class _FakeModel:
        sample_rate = 24_000

        def generate(self, _text: str, *, voice: str = "Vivian", stream: bool = False, streaming_interval: float = 0.45, verbose: bool = False) -> Any:
            del voice, streaming_interval, verbose
            if stream:
                yield types.SimpleNamespace(audio=np.zeros(4800, dtype=np.float32), sample_rate=24_000)
                yield types.SimpleNamespace(audio=np.zeros(4800, dtype=np.float32), sample_rate=24_000)
            else:
                yield types.SimpleNamespace(audio=np.zeros(2400, dtype=np.float32), sample_rate=24_000)

    fake_utils = types.SimpleNamespace(load_model=lambda _mid: _FakeModel())
    fake_tts_pkg = types.SimpleNamespace(utils=fake_utils)
    fake_root = types.SimpleNamespace(tts=fake_tts_pkg)
    old_mods = {k: sys.modules.get(k) for k in ("mlx_audio", "mlx_audio.tts", "mlx_audio.tts.utils")}
    old_has = mod._has_module
    try:
        sys.modules["mlx_audio"] = fake_root  # type: ignore[assignment]
        sys.modules["mlx_audio.tts"] = fake_tts_pkg  # type: ignore[assignment]
        sys.modules["mlx_audio.tts.utils"] = fake_utils  # type: ignore[assignment]
        mod._has_module = lambda name: True if name in {"mlx_audio", "numpy"} else old_has(name)
        res = mod.bench_mlx_tts("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit", voice="Vivian")
    finally:
        mod._has_module = old_has
        for k, prev in old_mods.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    assert len(res) == 3
    assert all(r.status == "ok" for r in res)
    assert res[0].stage == "tts:mlx_zh_6c"
    assert "chunks=2" in res[0].detail
