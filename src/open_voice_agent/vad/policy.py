"""Adaptive streaming endpoint policy over model probabilities and energy."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from open_voice_agent.vad.frame import PCM_FRAME_MS, PcmFrame


class VadState(str, Enum):
    IDLE = "idle"
    SPEAKING = "speaking"


class VadEventType(str, Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass(frozen=True, slots=True)
class AdaptiveVadConfig:
    start_threshold: float = 0.5
    end_threshold: float = 0.35
    start_window_ms: int = 160
    start_ratio: float = 0.6
    end_silence_ms: int = 640
    end_ratio: float = 0.0
    min_speech_ms: int = 320
    pre_roll_ms: int = 192
    initial_noise_floor_dbfs: float = -60.0
    min_snr_db: float | None = 8.0
    noise_ema_alpha: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 <= self.end_threshold < self.start_threshold <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= end < start <= 1")
        if not 0.0 < self.start_ratio <= 1.0:
            raise ValueError("start_ratio must be in (0, 1]")
        if not 0.0 <= self.end_ratio < 1.0:
            raise ValueError("end_ratio must be in [0, 1)")
        for name in ("start_window_ms", "end_silence_ms", "min_speech_ms", "pre_roll_ms"):
            value = getattr(self, name)
            if value < 0 or value % PCM_FRAME_MS:
                raise ValueError(f"{name} must be a non-negative multiple of {PCM_FRAME_MS}")
        if self.start_window_ms == 0:
            raise ValueError("start_window_ms must be positive")
        if self.end_silence_ms == 0:
            raise ValueError("end_silence_ms must be positive")
        if not 0.0 < self.noise_ema_alpha <= 1.0:
            raise ValueError("noise_ema_alpha must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class VadEvent:
    type: VadEventType
    frame_sequence: int
    probability: float
    energy_dbfs: float
    noise_floor_dbfs: float
    speech_duration_ms: int
    pre_roll: tuple[PcmFrame, ...] = ()


class VadEndpointPolicy(Protocol):
    @property
    def state(self) -> VadState: ...

    def process(self, frame: PcmFrame, probability: float) -> VadEvent | None: ...

    def reset(self) -> None: ...


class AdaptiveVadPolicy:
    """Apply hysteresis, pre-roll, silence endpointing, and a noise gate."""

    def __init__(self, config: AdaptiveVadConfig | None = None) -> None:
        self.config = config or AdaptiveVadConfig()
        self._start_hits: deque[bool] = deque(maxlen=self.config.start_window_ms // PCM_FRAME_MS)
        self._pre_roll: deque[PcmFrame] = deque(maxlen=self.config.pre_roll_ms // PCM_FRAME_MS)
        self.reset()

    @property
    def state(self) -> VadState:
        return self._state

    @property
    def noise_floor_dbfs(self) -> float:
        return self._noise_floor_dbfs

    def reset(self) -> None:
        self._state = VadState.IDLE
        self._noise_floor_dbfs = self.config.initial_noise_floor_dbfs
        self._speech_frames = 0
        self._end_speech_hits: deque[bool] = deque(maxlen=self.config.end_silence_ms // PCM_FRAME_MS)
        self._start_hits.clear()
        self._pre_roll.clear()

    def process(self, frame: PcmFrame, probability: float) -> VadEvent | None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")

        energy = frame.rms_dbfs
        if probability < self.config.end_threshold:
            alpha = self.config.noise_ema_alpha
            observed = max(-100.0, energy)
            self._noise_floor_dbfs = (1.0 - alpha) * self._noise_floor_dbfs + alpha * observed

        if self._state is VadState.IDLE:
            self._pre_roll.append(frame)
            clears_noise_gate = (
                self.config.min_snr_db is None or energy >= self._noise_floor_dbfs + self.config.min_snr_db
            )
            self._start_hits.append(probability >= self.config.start_threshold and clears_noise_gate)
            required = self._start_hits.maxlen or 1
            if len(self._start_hits) == required and sum(self._start_hits) / required >= self.config.start_ratio:
                self._state = VadState.SPEAKING
                self._speech_frames = 1
                self._end_speech_hits.clear()
                event = VadEvent(
                    type=VadEventType.SPEECH_START,
                    frame_sequence=frame.sequence,
                    probability=probability,
                    energy_dbfs=energy,
                    noise_floor_dbfs=self._noise_floor_dbfs,
                    speech_duration_ms=PCM_FRAME_MS,
                    pre_roll=tuple(self._pre_roll),
                )
                self._start_hits.clear()
                return event
            return None

        self._speech_frames += 1
        self._end_speech_hits.append(probability >= self.config.end_threshold)

        speech_duration_ms = self._speech_frames * PCM_FRAME_MS
        end_window_frames = self._end_speech_hits.maxlen or 1
        if (
            len(self._end_speech_hits) == end_window_frames
            and sum(self._end_speech_hits) / end_window_frames <= self.config.end_ratio
            and speech_duration_ms >= self.config.min_speech_ms
        ):
            event = VadEvent(
                type=VadEventType.SPEECH_END,
                frame_sequence=frame.sequence,
                probability=probability,
                energy_dbfs=energy,
                noise_floor_dbfs=self._noise_floor_dbfs,
                speech_duration_ms=speech_duration_ms,
            )
            self._state = VadState.IDLE
            self._speech_frames = 0
            self._end_speech_hits.clear()
            self._start_hits.clear()
            self._pre_roll.clear()
            return event
        return None
