"""Energy-based promotion for experimental adaptive VAD profiles."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from open_voice_agent.vad.frame import PCM_FRAME_MS, PcmFrame
from open_voice_agent.vad.policy import AdaptiveVadConfig, AdaptiveVadPolicy, VadEvent, VadEventType, VadState


@dataclass(frozen=True, slots=True)
class EnergyPromotionConfig:
    energy_thresholds_dbfs: tuple[float, ...] = (-120.0, -35.0, -30.0, -20.0)
    hits_to_promote: int = 2
    loud_duration_for_one_hit_ms: int = 320
    loud_duration_for_two_hits_ms: int = 1024
    min_strong_duration_ms: int = 512
    strong_probability_threshold: float = 0.5
    strong_probability_ratio: float = 0.2

    def __post_init__(self) -> None:
        if not self.energy_thresholds_dbfs or tuple(sorted(self.energy_thresholds_dbfs)) != self.energy_thresholds_dbfs:
            raise ValueError("energy_thresholds_dbfs must be non-empty and sorted")
        if self.hits_to_promote < 1:
            raise ValueError("hits_to_promote must be positive")
        for name in (
            "loud_duration_for_one_hit_ms",
            "loud_duration_for_two_hits_ms",
            "min_strong_duration_ms",
        ):
            value = getattr(self, name)
            if value < 0 or value % PCM_FRAME_MS:
                raise ValueError(f"{name} must be a non-negative multiple of {PCM_FRAME_MS}")
        if self.loud_duration_for_two_hits_ms < self.loud_duration_for_one_hit_ms:
            raise ValueError("two-hit duration must not be shorter than one-hit duration")
        if not 0.0 <= self.strong_probability_threshold <= 1.0:
            raise ValueError("strong_probability_threshold must be in [0, 1]")
        if not 0.0 <= self.strong_probability_ratio <= 1.0:
            raise ValueError("strong_probability_ratio must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class Promotion:
    previous_level: int
    new_level: int
    reason: str


class EnergyPromotionController:
    """Accumulate strong speech evidence and monotonically promote sensitivity levels."""

    def __init__(self, config: EnergyPromotionConfig | None = None) -> None:
        self.config = config or EnergyPromotionConfig()
        self.current_level = 0
        self._hits = [0] * len(self.config.energy_thresholds_dbfs)
        self.promotions: list[Promotion] = []
        self.reset_segment()

    @property
    def hits(self) -> tuple[int, ...]:
        return tuple(self._hits)

    def reset(self) -> None:
        self.current_level = 0
        self._hits = [0] * len(self.config.energy_thresholds_dbfs)
        self.promotions.clear()
        self.reset_segment()

    def reset_segment(self) -> None:
        self._energies: list[float] = []
        self._probabilities: list[float] = []
        self._continuous_loud_ms = 0
        self._one_hit_triggered = False
        self._two_hits_triggered = False
        self._segment_contributed_hits = 0

    def observe_frame(self, *, energy_dbfs: float, probability: float) -> Promotion | None:
        self._energies.append(energy_dbfs)
        self._probabilities.append(probability)
        is_loud = (
            energy_dbfs >= self.config.energy_thresholds_dbfs[self.current_level]
            and probability > self.config.strong_probability_threshold
        )
        if not is_loud:
            self._continuous_loud_ms = 0
            self._one_hit_triggered = False
            self._two_hits_triggered = False
            return None

        self._continuous_loud_ms += PCM_FRAME_MS
        level_hit = self.classify_level(energy_dbfs)
        promotion = None
        if (
            not self._two_hits_triggered
            and self._continuous_loud_ms >= self.config.loud_duration_for_two_hits_ms
        ):
            self._two_hits_triggered = True
            if not self._one_hit_triggered:
                self._one_hit_triggered = True
                promotion = self._register(level_hit, reason="continuous_loud_one_hit")
                self._segment_contributed_hits += 1
            second = self._register(level_hit, reason="continuous_loud_two_hits")
            self._segment_contributed_hits += 1
            return second or promotion
        if (
            not self._one_hit_triggered
            and self._continuous_loud_ms >= self.config.loud_duration_for_one_hit_ms
        ):
            self._one_hit_triggered = True
            self._segment_contributed_hits += 1
            return self._register(level_hit, reason="continuous_loud_one_hit")
        return promotion

    def finish_segment(self) -> Promotion | None:
        if self._segment_contributed_hits > 0 or not self._energies:
            return None
        duration_ms = len(self._energies) * PCM_FRAME_MS
        strong_ratio = sum(
            probability > self.config.strong_probability_threshold for probability in self._probabilities
        ) / len(self._probabilities)
        if duration_ms < self.config.min_strong_duration_ms or strong_ratio < self.config.strong_probability_ratio:
            return None
        mean_power = sum(10 ** (energy / 10) for energy in self._energies) / len(self._energies)
        segment_energy_dbfs = 10 * math.log10(mean_power) if mean_power > 0 else -120.0
        return self._register(self.classify_level(segment_energy_dbfs), reason="strong_segment")

    def classify_level(self, energy_dbfs: float) -> int:
        level = 0
        for index, threshold in enumerate(self.config.energy_thresholds_dbfs):
            if energy_dbfs >= threshold:
                level = index
        return level

    def _register(self, level_hit: int, *, reason: str) -> Promotion | None:
        bounded_level = max(0, min(level_hit, len(self._hits) - 1))
        for index in range(bounded_level + 1):
            self._hits[index] += 1
        for candidate in range(len(self._hits) - 1, self.current_level, -1):
            if self._hits[candidate] >= self.config.hits_to_promote:
                promotion = Promotion(self.current_level, candidate, reason)
                self.current_level = candidate
                self._hits[candidate] = 0
                self.promotions.append(promotion)
                return promotion
        return None


class HistoricalDynamicVadPolicy:
    """Apply historical energy promotion to probability-only endpoint profiles."""

    def __init__(
        self,
        base_config: AdaptiveVadConfig,
        *,
        promoted_start_ratio: float = 0.3,
        promotion_config: EnergyPromotionConfig | None = None,
    ) -> None:
        self._base_config = base_config
        self._promoted_start_ratio = promoted_start_ratio
        self._controller = EnergyPromotionController(promotion_config)
        self._policy = AdaptiveVadPolicy(base_config)

    @property
    def state(self) -> VadState:
        return self._policy.state

    @property
    def diagnostics(self) -> dict[str, Any]:
        return {
            "final_level": self._controller.current_level,
            "hits": self._controller.hits,
            "promotions": [
                {"previous_level": item.previous_level, "new_level": item.new_level, "reason": item.reason}
                for item in self._controller.promotions
            ],
        }

    def reset(self) -> None:
        self._controller.reset()
        self._policy = AdaptiveVadPolicy(self._base_config)

    def process(self, frame: PcmFrame, probability: float) -> VadEvent | None:
        was_speaking = self._policy.state is VadState.SPEAKING
        event = self._policy.process(frame, probability)
        if event is not None and event.type is VadEventType.SPEECH_START:
            self._controller.reset_segment()
        if was_speaking or (event is not None and event.type is VadEventType.SPEECH_START):
            self._controller.observe_frame(energy_dbfs=frame.rms_dbfs, probability=probability)
        if event is not None and event.type is VadEventType.SPEECH_END:
            self._controller.finish_segment()
            start_ratio = (
                self._promoted_start_ratio
                if self._controller.current_level > 0
                else self._base_config.start_ratio
            )
            self._policy = AdaptiveVadPolicy(replace(self._base_config, start_ratio=start_ratio))
        return event
