"""Unit tests for local ASR/TTS backends, friendly error diagnostics, doctor hints, and optimizer fallbacks."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from open_voice_agent import backends
from open_voice_agent.backends import (
    LocalKokoroTts,
    LocalMlxTts,
    LocalSherpaAsr,
    MacOsSayTts,
    _strip_wav_header,
    build_asr_backend,
    build_tts_backend,
    clear_mlx_cache,
)
from open_voice_agent.config import VoiceConfig
from open_voice_agent.hardware import detect_hardware, format_doctor_report
from open_voice_agent.optimizer import optimize_config
from open_voice_agent.session import format_user_error


def test_strip_wav_header_handles_riff_and_raw() -> None:
    wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + b"\x00" * 16 + b"data\x04\x00\x00\x00\x01\x02\x03\x04"
    assert _strip_wav_header(wav) == b"\x01\x02\x03\x04"
    assert _strip_wav_header(b"\x10\x20\x30\x40") == b"\x10\x20\x30\x40"


def test_local_sherpa_asr_streaming_and_tail_pad(tmp_path: Path) -> None:
    partials: list[str] = []

    class _FakeStream:
        def __init__(self) -> None:
            self.waveforms: list[int] = []
            self.finished = False

        def accept_waveform(self, _sr: int, samples: Any) -> None:
            self.waveforms.append(len(samples))

        def input_finished(self) -> None:
            self.finished = True

    class _FakeRecognizer:
        def __init__(self) -> None:
            self.streams: list[_FakeStream] = []
            self._ready_calls = 0

        def create_stream(self) -> _FakeStream:
            s = _FakeStream()
            self.streams.append(s)
            return s

        def is_ready(self, _stream: _FakeStream) -> bool:
            self._ready_calls += 1
            return self._ready_calls % 2 == 1

        def decode_stream(self, _stream: _FakeStream) -> None:
            return None

        def get_result(self, stream: _FakeStream) -> str:
            return "本地测试完整句" if stream.finished else "本地测试"

    async def _on_partial(text: str) -> None:
        partials.append(text)

    async def _run() -> None:
        asr = LocalSherpaAsr(tmp_path, on_partial=_on_partial)
        rec = _FakeRecognizer()
        asr._rec = rec
        asr._stream = rec.create_stream()

        await asr.send_audio(b"")
        await asr.send_audio(b"\x01\x00" * 512)
        assert partials == ["本地测试"]

        final_text = await asr.finish()
        assert final_text == "本地测试完整句"
        # Verify 0.6s (9600 samples) right-context tail padding
        assert rec.streams[0].waveforms[-1] == 9600
        assert rec.streams[0].finished is True

        await asr.reset()
        assert len(rec.streams) == 2
        await asr.close()
        assert asr._stream is None

    asyncio.run(_run())


def test_local_kokoro_tts_voice_warmup_and_chunking(tmp_path: Path) -> None:
    class _FakeAudio:
        samples = np.linspace(-0.5, 0.5, 3000, dtype=np.float32)

    class _FakeEngine:
        sample_rate = 24_000

        def __init__(self) -> None:
            self.calls: list[tuple[str, int, float]] = []

        def generate(self, text: str, *, sid: int, speed: float) -> _FakeAudio:
            self.calls.append((text, sid, speed))
            return _FakeAudio()

    async def _run() -> None:
        tts = LocalKokoroTts(tmp_path, voice="kokoro_zh_f2")
        eng = _FakeEngine()
        tts._engine = eng
        assert tts.voice == "kokoro_zh_f2"
        tts.set_voice("unknown_voice")
        assert tts.voice == "kokoro_zh_f1"
        await tts.warmup()

        async def _clauses() -> AsyncIterator[str]:
            yield "   "
            yield "你好世界"

        chunks = [c async for c in tts.synthesize_stream("t1", _clauses())]
        assert len(chunks) == 2  # 3000 samples * 2 bytes = 6000 bytes -> 4800 + 1200
        assert sum(len(c) for c in chunks) == 6000
        assert [c[0] for c in eng.calls] == ["你好，我在。", "你好世界"]
        await tts.close()

    asyncio.run(_run())


def test_macos_say_tts_flag_guard_and_backend_factories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cmds: list[list[str]] = []

    async def _fake_subproc(cmd: list[str]) -> int:
        cmds.append(cmd)
        if cmd[0] == "say":
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"AIFF")
        elif cmd[0] == "afconvert":
            wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + b"\x00" * 16 + b"data\x04\x00\x00\x00\x01\x00\x02\x00"
            Path(cmd[-1]).write_bytes(wav)
        return 0

    monkeypatch.setattr(backends, "_run_subproc", _fake_subproc)
    monkeypatch.setattr(backends.shutil, "which", lambda name: f"/usr/bin/{name}")

    async def _run() -> None:
        tts = MacOsSayTts(voice="Tingting")
        tts.set_voice("kokoro_zh_f1")
        assert tts.voice == "Tingting"

        async def _clauses() -> AsyncIterator[str]:
            yield "-5度"

        chunks = [c async for c in tts.synthesize_stream("t1", _clauses())]
        assert chunks == [b"\x01\x00\x02\x00"]
        # Verify `--` separates flags from leading-dash text
        assert "--" in cmds[0] and cmds[0][-1] == "-5度"
        await tts.close()

    asyncio.run(_run())

    # Verify build_asr_backend & build_tts_backend routing with mock local ONNX files
    (tmp_path / "x-asr").mkdir()
    (tmp_path / "x-asr" / "encoder.int8.onnx").write_bytes(b"0")
    (tmp_path / "x-asr" / "tokens.txt").write_text("a\n", encoding="utf-8")
    (tmp_path / "kokoro").mkdir()
    (tmp_path / "kokoro" / "model.int8.onnx").write_bytes(b"0")
    (tmp_path / "kokoro" / "voices.bin").write_bytes(b"0")

    cfg = VoiceConfig(models_dir=str(tmp_path), mode="local-onnx")
    assert isinstance(build_asr_backend(cfg, mode="local-onnx"), LocalSherpaAsr)
    assert isinstance(build_tts_backend(cfg, mode="local-onnx"), LocalKokoroTts)


def test_friendly_error_hints_doctor_and_optimizer_remote_fallback() -> None:
    assert "Ollama" in format_user_error(RuntimeError("Cannot connect to host 127.0.0.1:11434"), mode="local-lite")
    assert "远端推理服务" in format_user_error(RuntimeError("Cannot connect to host 127.0.0.1:18301"), mode="remote")
    assert format_user_error(ValueError("custom boom"), mode="remote") == "custom boom"

    hw = detect_hardware()
    doc_local = format_doctor_report(hw, active_mode="local-lite", ports={"ollama": False, "remote_llm": False, "remote_tts": False})
    assert "Next Step" in doc_local

    opt = optimize_config(
        "自动诊断",
        config=VoiceConfig(),
        hw=hw,
        telemetry_snapshot={"stats": {"round_count": 2, "p50_e2e_ms": 500.0, "barge_in_count": 0, "error_count": 2}},
        local_models={"kokoro": True},
        ports={"remote_tts": False},
    )
    assert opt["patch"]["mode"] == "local-onnx"

def test_kokoro_warmup_runs_one_shot_synthesis_and_llm_background_warmup(tmp_path: Path) -> None:
    import numpy as np

    from open_voice_agent.backends import LocalKokoroTts
    from open_voice_agent.config import VoiceConfig
    from open_voice_agent.session import VoiceSession

    generated: list[str] = []

    class _FakeKokoro:
        sample_rate = 24_000

        def generate(self, text: str, *, sid: int, speed: float) -> Any:
            del sid, speed
            generated.append(text)
            return type("_Audio", (), {"samples": np.zeros(240, dtype=np.float32)})()

    tts = LocalKokoroTts(tmp_path)
    tts._engine = _FakeKokoro()

    warmed_llm = False

    class _WarmLlm:
        async def warmup(self) -> None:
            nonlocal warmed_llm
            warmed_llm = True

        async def close(self) -> None:
            return None

    class _NoopAsr:
        async def close(self) -> None:
            return None

    async def _run() -> None:
        await tts.warmup()
        await tts.warmup()
        assert generated == ["你好，我在。"]

        async def _noop_json(_p: dict[str, Any]) -> None:
            return None

        async def _noop_bytes(_b: bytes) -> None:
            return None

        cfg = VoiceConfig(log_dir=str(tmp_path), mode="local-onnx")
        sess = VoiceSession(cfg, _noop_json, _noop_bytes, asr=_NoopAsr(), llm=_WarmLlm(), tts=tts, resolved_mode="local-onnx")
        await sess.start()
        await asyncio.sleep(0.05)
        await sess.close()
        assert warmed_llm is True

    asyncio.run(_run())


def test_download_models_script_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "download_models.py"
    spec = importlib.util.spec_from_file_location("download_models", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--dry-run", "--models-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "[plan] vad" in out
    assert "[plan] x-asr" in out
    assert "[plan] kokoro" in out


def test_local_mlx_tts_streaming_resample_cache_and_routing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import types

    clear_mlx_cache()
    loads: list[str] = []
    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeQwenMlxModel:
        sample_rate = 48_000

        def generate(
            self,
            text: str,
            *,
            voice: str | None = None,
            speed: float = 1.0,
            stream: bool = False,
            streaming_interval: float = 0.45,
            verbose: bool = False,
            ref_audio: str | None = None,
            ref_text: str | None = None,
        ) -> Any:
            calls.append(
                (
                    text,
                    {
                        "voice": voice,
                        "speed": speed,
                        "stream": stream,
                        "streaming_interval": streaming_interval,
                        "verbose": verbose,
                        "ref_audio": ref_audio,
                        "ref_text": ref_text,
                    },
                )
            )
            # 4800 samples @ 48kHz -> resamples cleanly to 2400 samples @ 24kHz (= 4800 bytes)
            yield types.SimpleNamespace(audio=np.full(4800, 0.25, dtype=np.float32), sample_rate=48_000)

    def _fake_load_model(model_id: str) -> _FakeQwenMlxModel:
        loads.append(model_id)
        return _FakeQwenMlxModel()

    fake_utils = types.SimpleNamespace(load_model=_fake_load_model)
    fake_tts_pkg = types.SimpleNamespace(utils=fake_utils)
    fake_root_pkg = types.SimpleNamespace(tts=fake_tts_pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio", fake_root_pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio.tts", fake_tts_pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", fake_utils)

    orig_find_spec = backends.importlib.util.find_spec
    monkeypatch.setattr(
        backends.importlib.util,
        "find_spec",
        lambda name: object() if name == "mlx_audio" else orig_find_spec(name),
    )

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF")

    async def _run() -> None:
        cfg = VoiceConfig(
            mode="local-mlx",
            tts_voice="zh_ref_studio_vivian",
            mlx_tts_model="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit",
        )
        tts = build_tts_backend(cfg, mode="local-mlx")
        assert isinstance(tts, LocalMlxTts)
        assert tts.voice == "Vivian"
        await tts.warmup()

        tts2 = LocalMlxTts("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit", voice="Serena")
        await tts2.warmup()
        assert len(loads) == 1  # shared cache + single warmup

        async def _clauses() -> AsyncIterator[str]:
            yield "第一句"

        chunks = [c async for c in tts2.synthesize_stream("t-mlx", _clauses())]
        assert sum(len(c) for c in chunks) == 4800  # 24kHz * 0.1s * 2 bytes
        assert calls[-1][1]["stream"] is True
        assert calls[-1][1]["voice"] == "Serena"

        # Cloning path uses ref_audio + ref_text instead of preset voice
        tts_clone = LocalMlxTts(
            "mlx-community/VoxCPM2-4bit",
            ref_audio=str(ref_wav),
            ref_text="这是参考录音。",
        )
        tts_clone._model = _FakeQwenMlxModel()
        clone_chunks = [c async for c in tts_clone.synthesize_stream("t-clone", _clauses())]
        assert len(clone_chunks) == 1
        assert calls[-1][1]["ref_audio"] == str(ref_wav)
        assert calls[-1][1]["ref_text"] == "这是参考录音。"
        assert calls[-1][1]["voice"] is None

    asyncio.run(_run())
    clear_mlx_cache()

    # Verify build_asr_backend routes local-mlx to x-asr when available
    (tmp_path / "x-asr").mkdir()
    (tmp_path / "x-asr" / "encoder.int8.onnx").write_bytes(b"0")
    (tmp_path / "x-asr" / "tokens.txt").write_text("a\n", encoding="utf-8")
    assert isinstance(build_asr_backend(VoiceConfig(models_dir=str(tmp_path)), mode="local-mlx"), LocalSherpaAsr)


def test_local_mlx_tts_cancel_does_not_block_and_neutral_playback_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time
    import types

    clear_mlx_cache()
    orig_find_spec = backends.importlib.util.find_spec
    monkeypatch.setattr(
        backends.importlib.util,
        "find_spec",
        lambda name: object() if name == "mlx_audio" else orig_find_spec(name),
    )

    # P2: build_tts_backend keeps MLX synthesis at neutral 1.0x so web/app.js WSOLA is the single speed control
    cfg = VoiceConfig(mode="local-mlx", playback_speed=1.35)
    built = build_tts_backend(cfg, mode="local-mlx")
    assert isinstance(built, LocalMlxTts)
    assert built._speed == 1.0

    # P1: cancelling an in-flight MLX stream returns immediately instead of waiting in finally
    started_second_chunk = threading.Event()
    release_worker = threading.Event()
    worker_exited = threading.Event()
    seen_speeds: list[float] = []

    class _SlowMlxModel:
        sample_rate = 24_000

        def generate(self, _text: str, *, speed: float = 1.0, stream: bool = False, verbose: bool = False) -> Any:
            del stream, verbose
            seen_speeds.append(speed)
            try:
                yield types.SimpleNamespace(audio=np.full(2400, 0.2, dtype=np.float32), sample_rate=24_000)
                started_second_chunk.set()
                release_worker.wait(timeout=2.0)
                yield types.SimpleNamespace(audio=np.full(2400, 0.2, dtype=np.float32), sample_rate=24_000)
            finally:
                worker_exited.set()

    built._model = _SlowMlxModel()

    async def _run() -> None:
        got_first = asyncio.Event()

        async def _clauses() -> AsyncIterator[str]:
            yield "这是一段会被打断的语音。"

        async def _consume() -> None:
            async for _chunk in built.synthesize_stream("t-cancel", _clauses()):
                got_first.set()

        task = asyncio.create_task(_consume())
        await asyncio.wait_for(got_first.wait(), timeout=1.0)
        assert await asyncio.to_thread(started_second_chunk.wait, 1.0)

        t0 = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.2, f"cancellation blocked for {elapsed:.3f}s waiting on MLX worker"

        # Worker finishes cleanly once unblocked
        release_worker.set()
        assert await asyncio.to_thread(worker_exited.wait, 1.0)

    asyncio.run(_run())
    assert seen_speeds == [1.0]
    clear_mlx_cache()
