import struct

import pytest

from open_voice_agent.vad.dynamic import (
    EnergyPromotionConfig,
    EnergyPromotionController,
    HistoricalDynamicVadPolicy,
)
from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.policy import AdaptiveVadConfig, VadEventType


def frame(sequence: int, amplitude: int = 16_384) -> PcmFrame:
    return PcmFrame(sequence=sequence, data=struct.pack("<512h", *([amplitude] * 512)))


def test_continuous_loud_speech_promotes_after_two_hits() -> None:
    controller = EnergyPromotionController()

    promotions = [controller.observe_frame(energy_dbfs=-18.0, probability=0.9) for _ in range(32)]

    assert controller.current_level == 3
    assert promotions[-1] is not None
    assert promotions[-1].new_level == 3  # type: ignore[union-attr]
    assert promotions[-1].reason == "continuous_loud_two_hits"  # type: ignore[union-attr]


def test_two_loud_bursts_can_accumulate_promotion_hits() -> None:
    controller = EnergyPromotionController()

    for _ in range(10):
        controller.observe_frame(energy_dbfs=-18.0, probability=0.9)
    controller.observe_frame(energy_dbfs=-60.0, probability=0.1)
    for _ in range(10):
        promotion = controller.observe_frame(energy_dbfs=-18.0, probability=0.9)

    assert promotion is not None
    assert controller.current_level == 3


def test_strong_segments_promote_when_no_realtime_hit_was_contributed() -> None:
    controller = EnergyPromotionController(
        EnergyPromotionConfig(
            loud_duration_for_one_hit_ms=1024,
            loud_duration_for_two_hits_ms=2048,
        )
    )

    for _ in range(16):
        controller.observe_frame(energy_dbfs=-25.0, probability=0.9)
    assert controller.finish_segment() is None
    controller.reset_segment()
    for _ in range(16):
        controller.observe_frame(energy_dbfs=-25.0, probability=0.9)
    promotion = controller.finish_segment()

    assert promotion is not None
    assert promotion.new_level == 2


def test_short_or_low_probability_segment_does_not_promote() -> None:
    controller = EnergyPromotionController()
    for _ in range(5):
        controller.observe_frame(energy_dbfs=-18.0, probability=0.1)

    assert controller.finish_segment() is None
    assert controller.current_level == 0


def test_dynamic_policy_reports_promotion_and_resets() -> None:
    base = AdaptiveVadConfig(
        start_window_ms=32,
        start_ratio=1.0,
        end_silence_ms=32,
        end_ratio=0.0,
        min_speech_ms=32,
        pre_roll_ms=0,
        min_snr_db=None,
    )
    promotion = EnergyPromotionConfig(
        energy_thresholds_dbfs=(-120.0, -20.0),
        hits_to_promote=1,
        loud_duration_for_one_hit_ms=32,
        loud_duration_for_two_hits_ms=32,
        min_strong_duration_ms=32,
    )
    policy = HistoricalDynamicVadPolicy(base, promotion_config=promotion)

    assert policy.process(frame(0), 0.9).type is VadEventType.SPEECH_START  # type: ignore[union-attr]
    assert policy.process(frame(1, 0), 0.0).type is VadEventType.SPEECH_END  # type: ignore[union-attr]
    assert policy.diagnostics["final_level"] == 1
    assert len(policy.diagnostics["promotions"]) == 1

    policy.reset()
    assert policy.diagnostics["final_level"] == 0
    assert policy.diagnostics["promotions"] == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"energy_thresholds_dbfs": ()},
        {"energy_thresholds_dbfs": (-20.0, -30.0)},
        {"hits_to_promote": 0},
        {"loud_duration_for_one_hit_ms": 10},
        {"loud_duration_for_one_hit_ms": 64, "loud_duration_for_two_hits_ms": 32},
        {"strong_probability_threshold": 1.1},
        {"strong_probability_ratio": -0.1},
    ],
)
def test_promotion_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        EnergyPromotionConfig(**kwargs)  # type: ignore[arg-type]
