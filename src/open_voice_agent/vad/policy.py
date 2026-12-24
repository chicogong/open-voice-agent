"""Adaptive streaming endpoint policy over model probabilities and energy."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from itertools import islice
from typing import Protocol

from open_voice_agent.vad.frame import PCM_FRAME_MS, PcmFrame


class VadState(str, Enum):
    IDLE = "idle"
    SPEAKING = "speaking"


class VadEventType(str, Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass(frozen=True, slots=True)
class DynamicSilenceConfig:
    """Adjust silence endpoint window based on accumulated speech duration.

    Piecewise-linearly interpolates a percentage delta from ``points`` (pairs of
    ``(speech_ms, grow_percent)``), clamps to ``[min_silence_ms, max_silence_ms]``,
    and quantizes down to the 32 ms PCM frame grid.
    """

    points: tuple[tuple[int, float], ...] = ((1000, -15.0), (4000, 0.0), (8000, 50.0))
    min_silence_ms: int = 320
    max_silence_ms: int = 2048
    enable_grow: bool = True
    enable_shrink: bool = True

    def __post_init__(self) -> None:
        if not self.points:
            raise ValueError("points must not be empty")
        prev_ms = 0
        for speech_ms, percent in self.points:
            if speech_ms <= prev_ms:
                raise ValueError("speech_ms in points must be positive and strictly increasing")
            if not math.isfinite(percent):
                raise ValueError("percent in points must be finite")
            prev_ms = speech_ms
        if self.min_silence_ms < PCM_FRAME_MS:
            raise ValueError(f"min_silence_ms must be >= {PCM_FRAME_MS}")
        if self.max_silence_ms < self.min_silence_ms:
            raise ValueError("max_silence_ms must be >= min_silence_ms")

    def window_frames(self, base_silence_ms: int, speech_duration_ms: int) -> int:
        if not self.enable_grow and not self.enable_shrink:
            return max(1, base_silence_ms // PCM_FRAME_MS)
        points = self.points
        if speech_duration_ms <= points[0][0]:
            percent = points[0][1]
        elif speech_duration_ms >= points[-1][0]:
            percent = points[-1][1]
        else:
            percent = 0.0
            for idx in range(len(points) - 1):
                x0, p0 = points[idx]
                x1, p1 = points[idx + 1]
                if x0 <= speech_duration_ms <= x1:
                    percent = p0 + (p1 - p0) * (speech_duration_ms - x0) / float(x1 - x0)
                    break
        if not self.enable_grow:
            percent = min(percent, 0.0)
        if not self.enable_shrink:
            percent = max(percent, 0.0)
        window_ms = int(base_silence_ms * (1.0 + percent / 100.0))
        clamped_ms = max(self.min_silence_ms, min(self.max_silence_ms, window_ms))
        return max(1, clamped_ms // PCM_FRAME_MS)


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
    dynamic_silence: DynamicSilenceConfig | None = None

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
        self._base_end_frames = self.config.end_silence_ms // PCM_FRAME_MS
        max_end_frames = self._base_end_frames
        if self.config.dynamic_silence is not None:
            max_end_frames = max(
                max_end_frames,
                self.config.dynamic_silence.max_silence_ms // PCM_FRAME_MS,
            )
        self._max_end_frames = max(1, max_end_frames)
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
        self._end_speech_hits: deque[bool] = deque(maxlen=self._max_end_frames)
        self._start_hits.clear()
        self._pre_roll.clear()

    def update_config(
        self,
        *,
        end_silence_ms: int | None = None,
        dynamic_silence: DynamicSilenceConfig | None = None,
        update_dynamic_silence: bool = False,
    ) -> AdaptiveVadConfig:
        """Hot-update silence endpointing parameters without resetting live noise floor or state."""
        new_cfg = replace(
            self.config,
            end_silence_ms=(
                self.config.end_silence_ms if end_silence_ms is None else end_silence_ms
            ),
            dynamic_silence=(
                dynamic_silence if update_dynamic_silence else self.config.dynamic_silence
            ),
        )
        self.config = new_cfg
        self._base_end_frames = new_cfg.end_silence_ms // PCM_FRAME_MS
        max_end_frames = self._base_end_frames
        if new_cfg.dynamic_silence is not None:
            max_end_frames = max(
                max_end_frames,
                new_cfg.dynamic_silence.max_silence_ms // PCM_FRAME_MS,
            )
        self._max_end_frames = max(1, max_end_frames)
        self._end_speech_hits = deque(self._end_speech_hits, maxlen=self._max_end_frames)
        return new_cfg

    def _effective_end_frames(self, speech_duration_ms: int) -> int:
        if self.config.dynamic_silence is None:
            return self._base_end_frames
        return self.config.dynamic_silence.window_frames(
            self.config.end_silence_ms,
            speech_duration_ms,
        )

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
        end_window_frames = self._effective_end_frames(speech_duration_ms)
        if len(self._end_speech_hits) >= end_window_frames and speech_duration_ms >= self.config.min_speech_ms:
            start_idx = len(self._end_speech_hits) - end_window_frames
            active_in_window = sum(islice(self._end_speech_hits, start_idx, None))
            if active_in_window / end_window_frames <= self.config.end_ratio:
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
