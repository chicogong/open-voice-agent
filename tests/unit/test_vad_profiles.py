import pytest

from open_voice_agent.vad.profiles import (
    COMPARISON_PROFILES,
    HISTORICAL_BASE_PROFILE,
    HISTORICAL_DYNAMIC_PROFILE,
    HISTORICAL_PROMOTED_PROFILE,
    RESPONSIVE_PROFILE,
    get_vad_profile,
)


def test_comparison_profiles_preserve_effective_frame_aligned_parameters() -> None:
    responsive = RESPONSIVE_PROFILE.config
    historical = HISTORICAL_BASE_PROFILE.config
    promoted = HISTORICAL_PROMOTED_PROFILE.config

    assert responsive.start_window_ms == 160
    assert responsive.start_ratio == 0.6
    assert responsive.end_ratio == 0.0
    assert responsive.min_snr_db == 8.0

    assert historical.start_window_ms == 512
    assert historical.start_ratio == 0.1
    assert historical.end_silence_ms == 672
    assert historical.end_ratio == 0.1
    assert historical.min_speech_ms == 1024
    assert historical.pre_roll_ms == 704
    assert historical.min_snr_db is None

    assert promoted.start_ratio == 0.3
    assert "energy promotion controller" in HISTORICAL_PROMOTED_PROFILE.unsupported_parameters
    assert HISTORICAL_DYNAMIC_PROFILE.policy_factory is not None
    assert [profile.name for profile in COMPARISON_PROFILES] == [
        "responsive",
        "historical-base",
        "historical-promoted",
        "historical-dynamic",
    ]


def test_get_vad_profile_resolves_names_and_rejects_unknown_values() -> None:
    assert get_vad_profile("responsive") is RESPONSIVE_PROFILE
    with pytest.raises(ValueError, match="unknown VAD profile.*historical-dynamic"):
        get_vad_profile("missing")
