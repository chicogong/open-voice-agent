"""Voice activity detection contracts, policies, and model adapters."""

from open_voice_agent.vad.comparison import VadComparisonResult, VadModelSpec, compare_vad
from open_voice_agent.vad.drc import AudioDRC, AudioDrcConfig
from open_voice_agent.vad.dynamic import EnergyPromotionConfig, EnergyPromotionController, HistoricalDynamicVadPolicy
from open_voice_agent.vad.evaluation import VadSegment, VadValidationReport, detect_frames, validate_wave
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PCM_FRAME_MS, PCM_SAMPLES_PER_FRAME, PcmFrame
from open_voice_agent.vad.model_store import SILERO_VAD_SHA256, SILERO_VAD_VERSION, ensure_silero_model
from open_voice_agent.vad.policy import (
    AdaptiveVadConfig,
    AdaptiveVadPolicy,
    DynamicSilenceConfig,
    VadEvent,
    VadEventType,
    VadState,
)
from open_voice_agent.vad.processor import VadProcessor
from open_voice_agent.vad.profiles import (
    COMPARISON_PROFILES,
    HISTORICAL_DYNAMIC_PROFILE,
    VadProfile,
    get_vad_profile,
)
from open_voice_agent.vad.silero import SileroVadOnnx, clear_silero_session_cache, preload_silero_session

__all__ = [
    "PCM_FRAME_BYTES",
    "PCM_FRAME_MS",
    "PCM_SAMPLES_PER_FRAME",
    "SILERO_VAD_SHA256",
    "SILERO_VAD_VERSION",
    "AdaptiveVadConfig",
    "AdaptiveVadPolicy",
    "AudioDRC",
    "AudioDrcConfig",
    "COMPARISON_PROFILES",
    "DynamicSilenceConfig",
    "EnergyPromotionConfig",
    "EnergyPromotionController",
    "HISTORICAL_DYNAMIC_PROFILE",
    "HistoricalDynamicVadPolicy",
    "PcmFrame",
    "SileroVadOnnx",
    "VadComparisonResult",
    "VadEvent",
    "VadEventType",
    "VadModelSpec",
    "VadProfile",
    "VadProcessor",
    "VadSegment",
    "VadState",
    "VadValidationReport",
    "clear_silero_session_cache",
    "compare_vad",
    "detect_frames",
    "ensure_silero_model",
    "get_vad_profile",
    "preload_silero_session",
    "validate_wave",
]
