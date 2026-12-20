"""Provider-neutral capabilities and contracts consumed by the runtime."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from open_voice_agent.runtime.audio import AudioFrame


class ProviderStage(str, Enum):
    ASR = "asr"
    LLM = "llm"
    TTS = "tts"
    REALTIME = "realtime"


class CancellationMode(str, Enum):
    NONE = "none"
    COOPERATIVE = "cooperative"
    NATIVE = "native"


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """Machine-readable behavior a session may rely on before starting work."""

    stage: ProviderStage
    streaming_input: bool
    streaming_output: bool
    cancellation: CancellationMode
    warmup: bool = False
    async_close: bool = False
    metrics: bool = False
    languages: tuple[str, ...] = ()
    sample_rates: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if any(not language.strip() for language in self.languages):
            raise ValueError("languages must contain non-empty identifiers")
        if len(set(self.languages)) != len(self.languages):
            raise ValueError("languages must not contain duplicates")
        if any(sample_rate <= 0 for sample_rate in self.sample_rates):
            raise ValueError("sample_rates must be positive")
        if len(set(self.sample_rates)) != len(self.sample_rates):
            raise ValueError("sample_rates must not contain duplicates")


@runtime_checkable
class ProviderMetadata(Protocol):
    capabilities: ProviderCapabilities


@runtime_checkable
class WarmableProvider(Protocol):
    async def warmup(self) -> None:
        """Prepare heavyweight state before the first user turn."""


@runtime_checkable
class AsyncCloseableProvider(Protocol):
    async def aclose(self) -> None:
        """Release provider-owned asynchronous resources idempotently."""


@runtime_checkable
class UtteranceASRProvider(ProviderMetadata, Protocol):
    """Batch boundary retained for deterministic and non-streaming runtimes."""

    async def transcribe(self, audio: bytes) -> str:
        """Return the final transcript for one complete utterance."""


@runtime_checkable
class LLMProvider(ProviderMetadata, Protocol):
    def stream(self, transcript: str) -> AsyncIterator[str]:
        """Yield response text chunks in display and synthesis order."""


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One completed user/assistant exchange retained by a session."""

    user: str
    assistant: str


@runtime_checkable
class ConversationalLLMProvider(LLMProvider, Protocol):
    def stream_conversation(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
    ) -> AsyncIterator[str]:
        """Yield a response using bounded, session-owned conversation history."""


@runtime_checkable
class TTSProvider(ProviderMetadata, Protocol):
    def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        """Yield acknowledgeable audio frames for a text chunk."""


@runtime_checkable
class StreamingTtsStream(Protocol):
    """Turn-scoped bidirectional TTS stream (e.g. WebSocket TTS with native cancel)."""

    async def send_text(self, text: str) -> None:
        """Push incremental text into the active synthesis stream."""

    async def flush(self) -> None:
        """Signal end-of-text so remaining audio is synthesized and yielded."""

    def frames(self) -> AsyncIterator[AudioFrame]:
        """Yield acknowledgeable audio frames as they arrive."""

    async def cancel(self) -> None:
        """Abort synthesis immediately (e.g. cooperative or remote cancel frame)."""

    async def aclose(self) -> None:
        """Release stream resources idempotently."""


@runtime_checkable
class StreamingInputTTSProvider(ProviderMetadata, Protocol):
    """TTS provider supporting a single streaming-input connection per turn."""

    async def open_stream(self, *, round_id: str) -> StreamingTtsStream:
        """Open a turn-scoped streaming TTS session."""


@runtime_checkable
class RealtimeSpeechStream(Protocol):
    """Bidirectional native speech-to-speech (S2S) session stream."""

    async def send_audio(self, pcm: bytes) -> None:
        """Stream user audio bytes to the realtime S2S backend."""

    async def commit(self) -> None:
        """Signal end of user turn when manual turn control is active."""

    async def cancel(self) -> None:
        """Cancel the active assistant audio response immediately."""

    def frames(self) -> AsyncIterator[AudioFrame]:
        """Yield assistant audio frames with transcript metadata."""

    async def aclose(self) -> None:
        """Close the realtime stream idempotently."""


@runtime_checkable
class RealtimeSpeechProvider(ProviderMetadata, Protocol):
    """Native speech-to-speech provider contract (e.g. OpenAI Realtime, Qwen-Omni)."""

    async def open_session(self, *, session_id: str) -> RealtimeSpeechStream:
        """Open a realtime bidirectional speech session."""
