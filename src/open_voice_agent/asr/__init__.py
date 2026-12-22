"""Streaming speech-recognition contracts and optional local adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from open_voice_agent.asr.model import (
    AsyncStreamingAsr,
    AsyncStreamingAsrProvider,
    StreamingAsr,
    StreamingAsrFactoryAdapter,
    StreamingAsrProvider,
    ThreadedAsyncAsrAdapter,
    TranscriptUpdate,
)
from open_voice_agent.asr.model_store import (
    X_ASR_ARCHIVE_SHA256,
    X_ASR_VERSION,
    XAsrModelFiles,
    ensure_x_asr_model,
)
from open_voice_agent.asr.sherpa import SherpaOnnxRecognizer, SherpaOnnxStreamingAsr
from open_voice_agent.asr.websocket import (
    StreamingAsrConfig,
    StreamingAsrProtocol,
    WebSocketStreamingAsrProvider,
    WebSocketStreamingAsrStream,
)

if TYPE_CHECKING:
    from open_voice_agent.asr.evaluation import AsrValidationReport, RealtimeAsrValidationReport

_EVALUATION_EXPORTS = {
    "AsrValidationReport",
    "RealtimeAsrValidationReport",
    "validate_asr_wave",
    "validate_realtime_asr_wave",
}


def __getattr__(name: str) -> object:
    """Load adapters with optional dependencies only when requested."""
    if name in _EVALUATION_EXPORTS:
        from open_voice_agent.asr import evaluation

        return getattr(evaluation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "X_ASR_ARCHIVE_SHA256",
    "X_ASR_VERSION",
    "AsrValidationReport",
    "AsyncStreamingAsr",
    "AsyncStreamingAsrProvider",
    "RealtimeAsrValidationReport",
    "SherpaOnnxRecognizer",
    "SherpaOnnxStreamingAsr",
    "StreamingAsr",
    "StreamingAsrConfig",
    "StreamingAsrFactoryAdapter",
    "StreamingAsrProtocol",
    "StreamingAsrProvider",
    "ThreadedAsyncAsrAdapter",
    "TranscriptUpdate",
    "WebSocketStreamingAsrProvider",
    "WebSocketStreamingAsrStream",
    "XAsrModelFiles",
    "ensure_x_asr_model",
    "validate_asr_wave",
    "validate_realtime_asr_wave",
]
