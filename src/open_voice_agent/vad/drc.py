"""Vectorized soft-knee Dynamic Range Compressor (AudioDRC) and optional comfort noise.

Uses ``numpy`` vectorization automatically when installed (10x+ faster than
per-sample Python loops on 32 ms PCM frames) while keeping a zero-dependency
stdlib ``array('h')`` fallback so ``open-voice-agent`` remains dependency-free.
"""

from __future__ import annotations

import math
import random
from array import array
from dataclasses import dataclass
from typing import Any

from open_voice_agent.vad.frame import PCM_FRAME_MS, PCM_SAMPLE_RATE, PcmFrame

_FULL_SCALE = 32768.0
_EPS = 1e-9

def _load_numpy() -> Any:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - optional extra
        return None
    return np


@dataclass(frozen=True, slots=True)
class AudioDrcConfig:
    """Configuration for frame-level soft-knee dynamic range compression."""

    threshold_dbfs: float = -24.0
    ratio: float = 3.0
    knee_db: float = 6.0
    makeup_gain_db: float = 6.0
    attack_ms: float = 10.0
    release_ms: float = 80.0
    add_noise_listening: bool = False
    noise_dbfs: float = -58.0
    noise_seed: int | None = None

    def __post_init__(self) -> None:
        if not -90.0 <= self.threshold_dbfs <= 0.0:
            raise ValueError("threshold_dbfs must be in [-90.0, 0.0]")
        if self.ratio < 1.0:
            raise ValueError("ratio must be >= 1.0")
        if self.knee_db < 0.0:
            raise ValueError("knee_db must be >= 0.0")
        if not -24.0 <= self.makeup_gain_db <= 36.0:
            raise ValueError("makeup_gain_db must be in [-24.0, 36.0]")
        if self.attack_ms <= 0.0 or self.release_ms <= 0.0:
            raise ValueError("attack_ms and release_ms must be positive")
        if not -96.0 <= self.noise_dbfs <= -20.0:
            raise ValueError("noise_dbfs must be in [-96.0, -20.0]")


class AudioDRC:
    """Stateful frame-level Dynamic Range Compressor with optional listening dither."""

    __slots__ = (
        "_attack_coeff",
        "_config",
        "_envelope_db",
        "_makeup_linear",
        "_noise_amp",
        "_np",
        "_np_rng",
        "_py_rng",
        "_release_coeff",
    )

    def __init__(self, config: AudioDrcConfig | None = None) -> None:
        self._config = config or AudioDrcConfig()
        self._attack_coeff = math.exp(-PCM_FRAME_MS / self._config.attack_ms)
        self._release_coeff = math.exp(-PCM_FRAME_MS / self._config.release_ms)
        self._makeup_linear = 10.0 ** (self._config.makeup_gain_db / 20.0)
        self._noise_amp = _FULL_SCALE * (10.0 ** (self._config.noise_dbfs / 20.0))
        self._envelope_db = -96.0
        self._py_rng = random.Random(self._config.noise_seed)
        self._np: Any = _load_numpy()
        self._np_rng: Any = (
            self._np.random.default_rng(self._config.noise_seed) if self._np is not None else None
        )

    @property
    def config(self) -> AudioDrcConfig:
        return self._config

    @property
    def uses_numpy(self) -> bool:
        return self._np is not None

    def reset(self) -> None:
        self._envelope_db = -96.0

    def _compute_gain_linear(self, rms_dbfs: float) -> float:
        coeff = self._attack_coeff if rms_dbfs > self._envelope_db else self._release_coeff
        self._envelope_db = coeff * self._envelope_db + (1.0 - coeff) * rms_dbfs

        cfg = self._config
        over_db = self._envelope_db - cfg.threshold_dbfs
        half_knee = cfg.knee_db * 0.5
        if cfg.knee_db > 0.0 and -half_knee < over_db < half_knee:
            delta = over_db + half_knee
            gain_reduction_db = ((1.0 / cfg.ratio) - 1.0) * (delta * delta) / (2.0 * cfg.knee_db)
        elif over_db > 0.0:
            gain_reduction_db = ((1.0 / cfg.ratio) - 1.0) * over_db
        else:
            gain_reduction_db = 0.0

        return float((10.0 ** (gain_reduction_db / 20.0)) * self._makeup_linear)

    def process_pcm(self, pcm: bytes) -> bytes:
        """Compress one little-endian PCM16 buffer and return compressed PCM16 bytes."""
        if not pcm:
            return pcm
        if len(pcm) % 2 != 0:
            raise ValueError("PCM16 byte length must be even")
        if self._np is not None:
            return self._process_numpy(pcm)
        return self._process_stdlib(pcm)

    def process_frame(self, frame: PcmFrame) -> PcmFrame:
        """Compress a canonical ``PcmFrame`` preserving sequence and sample rate."""
        return PcmFrame(
            sequence=frame.sequence,
            data=self.process_pcm(frame.data),
            sample_rate=frame.sample_rate or PCM_SAMPLE_RATE,
        )

    def _process_numpy(self, pcm: bytes) -> bytes:
        samples = self._np.frombuffer(pcm, dtype="<i2").astype(self._np.float32)
        rms = float(self._np.sqrt(self._np.mean(samples * samples))) / _FULL_SCALE
        rms_dbfs = 20.0 * math.log10(max(rms, _EPS))
        gain = self._compute_gain_linear(rms_dbfs)
        scaled = samples * gain
        if self._config.add_noise_listening and self._np_rng is not None:
            noise = self._np_rng.uniform(-self._noise_amp, self._noise_amp, size=scaled.shape)
            scaled = scaled + noise.astype(self._np.float32)
        clipped = self._np.clip(self._np.rint(scaled), -32768.0, 32767.0).astype("<i2")
        return bytes(clipped.tobytes())

    def _process_stdlib(self, pcm: bytes) -> bytes:
        samples = array("h")
        samples.frombytes(pcm)
        n = len(samples)
        if n == 0:
            return pcm
        mean_sq = sum(s * s for s in samples) / n
        rms_dbfs = 20.0 * math.log10(max(math.sqrt(mean_sq) / _FULL_SCALE, _EPS))
        gain = self._compute_gain_linear(rms_dbfs)
        add_noise = self._config.add_noise_listening
        noise_amp = self._noise_amp
        rng = self._py_rng
        out = array("h")
        for s in samples:
            val = s * gain
            if add_noise:
                val += rng.uniform(-noise_amp, noise_amp)
            if val > 32767.0:
                out.append(32767)
            elif val < -32768.0:
                out.append(-32768)
            else:
                out.append(int(round(val)))
        return out.tobytes()
