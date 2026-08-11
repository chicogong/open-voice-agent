"""Provider-neutral incremental speech-recognition contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from open_voice_agent.runtime.providers import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.vad.frame import PCM_SAMPLE_RATE, PcmFrame


@dataclass(frozen=True, slots=True)
class TranscriptUpdate:
    """A replaceable partial hypothesis or immutable final transcript."""

    text: str
    is_final: bool


class StreamingAsr(Protocol):
    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        """Consume one canonical frame and optionally emit a changed partial."""

    def finish(self) -> TranscriptUpdate | None:
        """End the utterance and emit its final transcript once."""

    def reset(self) -> None:
        """Start a new independent utterance."""


@runtime_checkable
class StreamingAsrProvider(Protocol):
    """Create isolated incremental ASR state for one utterance."""

    capabilities: ProviderCapabilities

    def create_stream(self) -> StreamingAsr:
        """Return a fresh stream that owns no state from prior utterances."""


class StreamingAsrFactoryAdapter:
    """Attach explicit provider metadata to a legacy stream factory."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=True,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        sample_rates=(PCM_SAMPLE_RATE,),
    )

    def __init__(self, factory: Callable[[], StreamingAsr]) -> None:
        self._factory = factory

    def create_stream(self) -> StreamingAsr:
        return self._factory()
