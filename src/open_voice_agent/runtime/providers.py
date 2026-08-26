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


# Compatibility alias. New orchestration code should name the batch boundary
# explicitly and use StreamingAsrProvider for live audio.
ASRProvider = UtteranceASRProvider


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
