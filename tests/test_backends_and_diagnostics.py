"""Unit tests for local ASR/TTS backends, friendly error diagnostics, doctor hints, and optimizer fallbacks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from open_voice_agent import backends
from open_voice_agent.backends import (
    LocalKokoroTts,
    LocalSherpaAsr,
    MacOsSayTts,
    _strip_wav_header,
    build_asr_backend,
    build_tts_backend,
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
