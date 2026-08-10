import struct

import pytest

from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.policy import AdaptiveVadConfig, AdaptiveVadPolicy, VadEventType, VadState


def frame(sequence: int, *, amplitude: int = 16_384) -> PcmFrame:
    return PcmFrame(sequence=sequence, data=struct.pack("<512h", *([amplitude] * 512)))


def test_policy_uses_start_ratio_hysteresis_preroll_and_silence_endpoint() -> None:
    policy = AdaptiveVadPolicy()
    probabilities = [0.1, 0.1, 0.8, 0.8, 0.8]
    start = None
    for sequence, probability in enumerate(probabilities):
        start = policy.process(frame(sequence), probability)

    assert start is not None
    assert start.type is VadEventType.SPEECH_START
    assert start.frame_sequence == 4
    assert len(start.pre_roll) == 5
    assert policy.state is VadState.SPEAKING

    assert policy.process(frame(5), 0.4) is None
    end = None
    for sequence in range(6, 26):
        end = policy.process(frame(sequence, amplitude=0), 0.1)

    assert end is not None
    assert end.type is VadEventType.SPEECH_END
    assert end.frame_sequence == 25
    assert end.speech_duration_ms == 22 * 32
    assert policy.state is VadState.IDLE


def test_noise_floor_adapts_only_on_nonspeech_frames() -> None:
    config = AdaptiveVadConfig(noise_ema_alpha=0.5)
    policy = AdaptiveVadPolicy(config)

    policy.process(frame(0, amplitude=0), 0.0)
    after_silence = policy.noise_floor_dbfs
    policy.process(frame(1), 0.9)

    assert after_silence == -80.0
    assert policy.noise_floor_dbfs == after_silence


def test_energy_gate_blocks_high_probability_low_energy_input() -> None:
    policy = AdaptiveVadPolicy()

    events = [policy.process(frame(sequence, amplitude=0), 0.99) for sequence in range(10)]

    assert events == [None] * 10
    assert policy.state is VadState.IDLE


def test_energy_gate_can_be_disabled_for_historical_comparison() -> None:
    policy = AdaptiveVadPolicy(AdaptiveVadConfig(min_snr_db=None))

    events = [policy.process(frame(sequence, amplitude=0), 0.99) for sequence in range(5)]

    assert events[-1] is not None
    assert policy.state is VadState.SPEAKING


def test_end_ratio_allows_sparse_speech_inside_endpoint_window() -> None:
    policy = AdaptiveVadPolicy(
        AdaptiveVadConfig(
            start_window_ms=32,
            start_ratio=1.0,
            end_silence_ms=64,
            end_ratio=0.5,
            min_speech_ms=32,
            min_snr_db=None,
        )
    )
    start = policy.process(frame(0), 0.9)
    assert start is not None
    assert start.type is VadEventType.SPEECH_START

    assert policy.process(frame(1), 0.4) is None
    end = policy.process(frame(2, amplitude=0), 0.1)

    assert end is not None
    assert end.type is VadEventType.SPEECH_END


def test_policy_reset_and_probability_validation() -> None:
    policy = AdaptiveVadPolicy()
    policy.process(frame(0, amplitude=0), 0.0)
    policy.reset()

    assert policy.state is VadState.IDLE
    assert policy.noise_floor_dbfs == -60.0
    with pytest.raises(ValueError, match="probability"):
        policy.process(frame(1), 1.1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_threshold": 0.3, "end_threshold": 0.4},
        {"start_ratio": 0.0},
        {"end_ratio": 1.0},
        {"start_window_ms": 0},
        {"end_silence_ms": 0},
        {"end_silence_ms": 10},
        {"noise_ema_alpha": 0.0},
    ],
)
def test_policy_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AdaptiveVadConfig(**kwargs)  # type: ignore[arg-type]
