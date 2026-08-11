"""Streaming speech-recognition contracts and local adapters."""

from open_voice_agent.asr.evaluation import AsrValidationReport, validate_asr_wave
from open_voice_agent.asr.model import StreamingAsr, StreamingAsrProvider, TranscriptUpdate
from open_voice_agent.asr.model_store import (
    X_ASR_ARCHIVE_SHA256,
    X_ASR_VERSION,
    XAsrModelFiles,
    ensure_x_asr_model,
)
from open_voice_agent.asr.sherpa import SherpaOnnxRecognizer, SherpaOnnxStreamingAsr

__all__ = [
    "X_ASR_ARCHIVE_SHA256",
    "X_ASR_VERSION",
    "AsrValidationReport",
    "SherpaOnnxRecognizer",
    "SherpaOnnxStreamingAsr",
    "StreamingAsr",
    "StreamingAsrProvider",
    "TranscriptUpdate",
    "XAsrModelFiles",
    "ensure_x_asr_model",
    "validate_asr_wave",
]
