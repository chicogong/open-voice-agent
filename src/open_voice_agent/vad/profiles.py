"""Named VAD parameter sets for controlled comparison."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from open_voice_agent.vad.dynamic import HistoricalDynamicVadPolicy
from open_voice_agent.vad.policy import AdaptiveVadConfig, AdaptiveVadPolicy, VadEndpointPolicy


@dataclass(frozen=True, slots=True)
class VadProfile:
    name: str
    description: str
    config: AdaptiveVadConfig
    unsupported_parameters: tuple[str, ...] = ()
    policy_factory: Callable[[], VadEndpointPolicy] | None = None

    def build_policy(self) -> VadEndpointPolicy:
        if self.policy_factory is not None:
            return self.policy_factory()
        return AdaptiveVadPolicy(self.config)


RESPONSIVE_PROFILE = VadProfile(
    name="responsive",
    description="Current low-latency defaults with an adaptive energy gate.",
    config=AdaptiveVadConfig(),
)

FAST_PROFILE = VadProfile(
    name="fast",
    description="Lower-latency endpointing (448ms silence) for quiet rooms and headsets.",
    config=AdaptiveVadConfig(
        start_threshold=0.5,
        end_threshold=0.35,
        start_window_ms=128,
        start_ratio=0.6,
        end_silence_ms=448,
        min_speech_ms=256,
        pre_roll_ms=192,
        min_snr_db=8.0,
    ),
)

NOISY_PROFILE = VadProfile(
    name="noisy",
    description="Higher SNR gate and hysteresis for open speakers and noisy rooms.",
    config=AdaptiveVadConfig(
        start_threshold=0.6,
        end_threshold=0.4,
        start_window_ms=192,
        start_ratio=0.7,
        end_silence_ms=704,
        min_speech_ms=320,
        pre_roll_ms=256,
        min_snr_db=12.0,
    ),
)

HISTORICAL_BASE_PROFILE = VadProfile(
    name="historical-base",
    description="Historical base probability and endpoint parameters, represented at 32ms frame precision.",
    config=AdaptiveVadConfig(
        start_threshold=0.5,
        end_threshold=0.35,
        start_window_ms=512,
        start_ratio=0.1,
        end_silence_ms=672,
        end_ratio=0.1,
        min_speech_ms=1024,
        pre_roll_ms=704,
        min_snr_db=None,
    ),
    unsupported_parameters=("DRC", "noise injection", "remote overrides"),
)

HISTORICAL_PROMOTED_PROFILE = VadProfile(
    name="historical-promoted",
    description="Historical promoted probability ratio without the unavailable DRC transformation.",
    config=AdaptiveVadConfig(
        start_threshold=0.5,
        end_threshold=0.35,
        start_window_ms=512,
        start_ratio=0.3,
        end_silence_ms=672,
        end_ratio=0.1,
        min_speech_ms=1024,
        pre_roll_ms=704,
        min_snr_db=None,
    ),
    unsupported_parameters=(
        "DRC thresholds -25/-22/-20 dBFS",
        "noise weights 0.005/0.02",
        "energy promotion controller",
        "remote overrides",
    ),
)

HISTORICAL_DYNAMIC_PROFILE = VadProfile(
    name="historical-dynamic",
    description="Historical energy-hit promotion with independently implemented endpoint behavior.",
    config=HISTORICAL_BASE_PROFILE.config,
    unsupported_parameters=(
        "DRC thresholds -32/-25/-22/-20 dBFS",
        "noise weights 0.005/0.02",
        "pre-roll frames in strong-segment statistics",
        "remote overrides",
    ),
    policy_factory=lambda: HistoricalDynamicVadPolicy(HISTORICAL_BASE_PROFILE.config),
)

COMPARISON_PROFILES = (
    RESPONSIVE_PROFILE,
    HISTORICAL_BASE_PROFILE,
    HISTORICAL_PROMOTED_PROFILE,
    HISTORICAL_DYNAMIC_PROFILE,
)

ALL_PROFILES = (
    RESPONSIVE_PROFILE,
    FAST_PROFILE,
    NOISY_PROFILE,
    HISTORICAL_BASE_PROFILE,
    HISTORICAL_PROMOTED_PROFILE,
    HISTORICAL_DYNAMIC_PROFILE,
)


def get_vad_profile(name: str) -> VadProfile:
    for profile in ALL_PROFILES:
        if profile.name == name:
            return profile
    choices = ", ".join(profile.name for profile in ALL_PROFILES)
    raise ValueError(f"unknown VAD profile {name!r}; choose one of: {choices}")
