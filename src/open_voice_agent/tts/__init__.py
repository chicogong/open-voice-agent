"""Streaming text-to-speech contracts and local adapters."""

from open_voice_agent.tts.kokoro import KokoroStreamingTts
from open_voice_agent.tts.model_store import (
    KOKORO_ARCHIVE_SHA256,
    KOKORO_VERSION,
    KokoroModelFiles,
    ensure_kokoro_model,
)
from open_voice_agent.tts.sentences import SentenceBuffer
from open_voice_agent.tts.streaming import (
    StreamingInputTTSConfig,
    StreamingTtsProtocol,
    StreamingWebSocketConnection,
    StreamingWebSocketConnector,
    WebSocketStreamingTTSProvider,
    WireAudioMessage,
    decode_wire_message,
    encode_cancel_payload,
    encode_text_payload,
)

__all__ = [
    "KOKORO_ARCHIVE_SHA256",
    "KOKORO_VERSION",
    "KokoroModelFiles",
    "KokoroStreamingTts",
    "SentenceBuffer",
    "StreamingInputTTSConfig",
    "StreamingTtsProtocol",
    "StreamingWebSocketConnection",
    "StreamingWebSocketConnector",
    "WebSocketStreamingTTSProvider",
    "WireAudioMessage",
    "decode_wire_message",
    "encode_cancel_payload",
    "encode_text_payload",
    "ensure_kokoro_model",
]
