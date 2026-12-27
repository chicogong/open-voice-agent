"""Pluggable local & hybrid ASR/TTS backends: Sherpa-ONNX x-asr, Kokoro int8, and macOS Say."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np

from .asr import StreamingAsr
from .config import VoiceConfig
from .tts import StreamingTts

PartialCallback = Callable[[str], Awaitable[None]]

KOKORO_VOICE_MAP: dict[str, int] = {
    "": 45,  # Chinese female (natural)
    "kokoro_zh_f1": 45,
    "kokoro_zh_f2": 46,
    "kokoro_zh_m1": 49,
    "kokoro_en_f1": 0,
}

LOCAL_VOICE_PRESETS: list[dict[str, str]] = [
    {"id": "kokoro_zh_f1", "label": "Kokoro 中文女声 1"},
    {"id": "kokoro_zh_f2", "label": "Kokoro 中文女声 2"},
    {"id": "kokoro_zh_m1", "label": "Kokoro 中文男声"},
    {"id": "kokoro_en_f1", "label": "Kokoro English"},
]


def discover_models_dir(explicit_dir: str = "") -> Path | None:
    """Locate a .models directory containing local ONNX voice assets."""
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir).expanduser())
    env_dir = os.getenv("OVA_MODELS_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend(
        [
            Path.cwd() / ".models",
            Path(__file__).resolve().parents[2] / ".models",
            Path.home() / ".cache" / "open-voice-agent" / "models",
            Path.home() / ".open-voice-agent" / "models",
        ]
    )
    for path in candidates:
        if path.is_dir():
            return path
    return None


def inspect_local_models(explicit_dir: str = "") -> dict[str, Any]:
    """Check which local ONNX models (silero_vad, x-asr, kokoro) exist on disk."""
    root = discover_models_dir(explicit_dir)
    if root is None:
        return {"models_dir": "", "silero_vad": False, "x_asr": False, "kokoro": False}
    return {
        "models_dir": str(root),
        "silero_vad": (root / "silero_vad.onnx").exists(),
        "x_asr": (root / "x-asr" / "encoder.int8.onnx").exists()
        and (root / "x-asr" / "tokens.txt").exists(),
        "kokoro": (root / "kokoro" / "model.int8.onnx").exists()
        and (root / "kokoro" / "voices.bin").exists(),
    }


def _strip_wav_header(data: bytes) -> bytes:
    if len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        idx = data.find(b"data")
        if idx != -1 and idx + 8 <= len(data):
            return data[idx + 8 :]
        return data[44:]
    return data


class LocalSherpaAsr:
    """Offline streaming transducer ASR using local Sherpa-ONNX x-asr (16 kHz PCM16LE)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        on_partial: PartialCallback | None = None,
        num_threads: int = 4,
    ) -> None:
        self._model_dir = model_dir
        self._on_partial = on_partial
        self._num_threads = num_threads
        self._recognizer: Any = None
        self._stream: Any = None
        self._last_text = ""

    def _ensure_loaded(self) -> Any:
        if self._recognizer is None:
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(self._model_dir / "tokens.txt"),
                encoder=str(self._model_dir / "encoder.int8.onnx"),
                decoder=str(self._model_dir / "decoder.onnx"),
                joiner=str(self._model_dir / "joiner.int8.onnx"),
                num_threads=self._num_threads,
                sample_rate=16_000,
                feature_dim=80,
            )
        if self._stream is None:
            self._stream = self._recognizer.create_stream()
        return self._recognizer

    def _decode_chunk_sync(self, pcm_16k: bytes) -> str:
        rec = self._ensure_loaded()
        samples = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32) / 32768.0
        self._stream.accept_waveform(16_000, samples)
        while rec.is_ready(self._stream):
            rec.decode_stream(self._stream)
        return str(rec.get_result(self._stream)).strip()

    async def send_audio(self, pcm_16k: bytes) -> None:
        if not pcm_16k:
            return
        text = await asyncio.to_thread(self._decode_chunk_sync, pcm_16k)
        if text and text != self._last_text:
            self._last_text = text
            if self._on_partial is not None:
                await self._on_partial(text)

    def _finish_sync(self) -> str:
        if self._recognizer is None or self._stream is None:
            return self._last_text
        tail = np.zeros(4800, dtype=np.float32)
        self._stream.accept_waveform(16_000, tail)
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        return str(self._recognizer.get_result(self._stream)).strip() or self._last_text

    async def finish(self) -> str:
        return await asyncio.to_thread(self._finish_sync)

    async def reset(self) -> None:
        self._last_text = ""
        if self._recognizer is not None:
            self._stream = self._recognizer.create_stream()
        else:
            self._stream = None

    async def close(self) -> None:
        self._stream = None
        self._last_text = ""


class LocalKokoroTts:
    """Offline 24 kHz multi-lingual TTS using local Sherpa-ONNX Kokoro int8."""

    def __init__(
        self,
        model_dir: Path,
        *,
        voice: str = "kokoro_zh_f1",
        speed: float = 1.05,
        num_threads: int = 4,
    ) -> None:
        self._model_dir = model_dir
        self._voice = voice or "kokoro_zh_f1"
        self._speed = speed
        self._num_threads = num_threads
        self.sample_rate = 24_000
        self._engine: Any = None

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        cleaned = voice.strip()
        self._voice = cleaned if cleaned in KOKORO_VOICE_MAP else "kokoro_zh_f1"

    def _ensure_loaded(self) -> Any:
        if self._engine is None:
            import sherpa_onnx

            m = self._model_dir
            lexicons = [
                str(p)
                for p in (m / "lexicon-us-en.txt", m / "lexicon-zh.txt")
                if p.exists()
            ]
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=str(m / "model.int8.onnx"),
                        voices=str(m / "voices.bin"),
                        tokens=str(m / "tokens.txt"),
                        data_dir=str(m / "espeak-ng-data"),
                        dict_dir=str(m / "dict"),
                        lexicon=",".join(lexicons),
                    ),
                    num_threads=self._num_threads,
                )
            )
            self._engine = sherpa_onnx.OfflineTts(cfg)
            self.sample_rate = int(getattr(self._engine, "sample_rate", 24_000))
        return self._engine

    async def warmup(self) -> None:
        await asyncio.to_thread(self._ensure_loaded)

    def _synth_clause_sync(self, text: str) -> bytes:
        engine = self._ensure_loaded()
        sid = KOKORO_VOICE_MAP.get(self._voice, 45)
        audio = engine.generate(text, sid=sid, speed=self._speed)
        samples = np.asarray(audio.samples, dtype=np.float32)
        pcm16 = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
        return pcm16.tobytes()

    async def synthesize_stream(
        self,
        task_id: str,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[bytes]:
        del task_id
        async for clause in text_chunks:
            text = clause.strip()
            if not text:
                continue
            pcm = await asyncio.to_thread(self._synth_clause_sync, text)
            if not pcm:
                continue
            step = 4800  # 100 ms @ 24 kHz PCM16LE
            for i in range(0, len(pcm), step):
                yield pcm[i : i + step]

    async def close(self) -> None:
        return None


class MacOsSayTts:
    """Zero-download local TTS on macOS using native `say` + `afconvert` -> 24 kHz PCM16LE."""

    def __init__(self, *, voice: str = "Tingting", rate_wpm: int = 210, sample_rate: int = 24_000) -> None:
        self._voice = voice or "Tingting"
        self._rate_wpm = rate_wpm
        self.sample_rate = sample_rate

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        cleaned = voice.strip()
        if not cleaned or cleaned.startswith(("zh_ref_", "kokoro_")):
            self._voice = "Tingting"
        else:
            self._voice = cleaned

    async def warmup(self) -> None:
        return None

    async def _synth_clause(self, text: str) -> bytes:
        if not shutil.which("say") or not shutil.which("afconvert"):
            raise RuntimeError("macOS native `say`/`afconvert` unavailable on this host")
        with tempfile.TemporaryDirectory(prefix="ova_say_") as tmpdir:
            aiff = Path(tmpdir) / "out.aiff"
            wav = Path(tmpdir) / "out.wav"
            proc1 = await asyncio.create_subprocess_exec(
                "say",
                "-v",
                self._voice,
                "-r",
                str(self._rate_wpm),
                "-o",
                str(aiff),
                text,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                rc1 = await proc1.wait()
            except asyncio.CancelledError:
                with contextlib.suppress(ProcessLookupError):
                    proc1.kill()
                raise
            if rc1 != 0 or not aiff.exists():
                return b""

            proc2 = await asyncio.create_subprocess_exec(
                "afconvert",
                "-f",
                "WAVE",
                "-d",
                f"LEI16@{self.sample_rate}",
                "-c",
                "1",
                str(aiff),
                str(wav),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                rc2 = await proc2.wait()
            except asyncio.CancelledError:
                with contextlib.suppress(ProcessLookupError):
                    proc2.kill()
                raise
            if rc2 != 0 or not wav.exists():
                return b""
            pcm = _strip_wav_header(wav.read_bytes())
            return pcm[: len(pcm) - (len(pcm) % 2)]

    async def synthesize_stream(
        self,
        task_id: str,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[bytes]:
        del task_id
        async for clause in text_chunks:
            text = clause.strip()
            if not text:
                continue
            pcm = await self._synth_clause(text)
            if not pcm:
                continue
            step = 4800  # 100 ms @ 24 kHz PCM16LE
            for i in range(0, len(pcm), step):
                yield pcm[i : i + step]

    async def close(self) -> None:
        return None


def build_asr_backend(
    config: VoiceConfig,
    *,
    mode: str,
    on_partial: PartialCallback | None = None,
) -> StreamingAsr | LocalSherpaAsr:
    """Instantiate the appropriate ASR backend for the resolved runtime mode."""
    if mode in {"local-onnx", "hybrid"}:
        models = inspect_local_models(config.models_dir)
        if models["x_asr"]:
            return LocalSherpaAsr(Path(models["models_dir"]) / "x-asr", on_partial=on_partial)
    return StreamingAsr(
        config.asr_url,
        finish_timeout_s=config.asr_finish_timeout_s,
        on_partial=on_partial,
    )


def build_tts_backend(
    config: VoiceConfig,
    *,
    mode: str,
) -> StreamingTts | LocalKokoroTts | MacOsSayTts:
    """Instantiate the appropriate TTS backend for the resolved runtime mode."""
    if mode == "local-onnx":
        models = inspect_local_models(config.models_dir)
        if models["kokoro"]:
            return LocalKokoroTts(
                Path(models["models_dir"]) / "kokoro",
                voice=config.tts_voice if config.tts_voice in KOKORO_VOICE_MAP else "kokoro_zh_f1",
            )
    if mode == "local-lite" and shutil.which("say") and shutil.which("afconvert"):
        return MacOsSayTts(
            voice=config.tts_voice
            if config.tts_voice and not config.tts_voice.startswith(("zh_ref_", "kokoro_"))
            else "Tingting",
            sample_rate=config.tts_sample_rate,
        )
    return StreamingTts(
        config.tts_url,
        voice=config.tts_voice,
        sample_rate=config.tts_sample_rate,
    )
