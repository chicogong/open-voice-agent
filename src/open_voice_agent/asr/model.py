"""Provider-neutral incremental speech-recognition contract."""

from __future__ import annotations

import asyncio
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


@runtime_checkable
class AsyncStreamingAsr(Protocol):
    """Async incremental ASR stream suitable for WebSocket cloud or off-thread local decoders."""

    async def send_audio(self, frame: PcmFrame) -> TranscriptUpdate | None:
        """Consume one canonical frame asynchronously and optionally emit a partial."""

    async def finish(self) -> TranscriptUpdate | None:
        """End the utterance asynchronously and emit its final transcript once."""

    async def reset(self) -> None:
        """Abort or reset the utterance state."""

    async def aclose(self) -> None:
        """Release underlying stream resources idempotently."""


@runtime_checkable
class AsyncStreamingAsrProvider(Protocol):
    """Create isolated async incremental ASR streams (e.g. cloud WebSocket or threaded local)."""

    capabilities: ProviderCapabilities

    async def open_stream(self) -> AsyncStreamingAsr:
        """Open a fresh async stream owning no state from prior utterances."""


class _ThreadedAsyncAsrStream:
    """Run a synchronous StreamingAsr off the asyncio event loop."""

    def __init__(self, stream: StreamingAsr) -> None:
        self._stream = stream
        self._closed = False

    async def send_audio(self, frame: PcmFrame) -> TranscriptUpdate | None:
        return await asyncio.to_thread(self._stream.accept, frame)

    async def finish(self) -> TranscriptUpdate | None:
        return await asyncio.to_thread(self._stream.finish)

    async def reset(self) -> None:
        await asyncio.to_thread(self._stream.reset)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await asyncio.to_thread(self._stream.reset)


class ThreadedAsyncAsrAdapter:
    """Wrap any synchronous StreamingAsrProvider so decoding never blocks the event loop."""

    def __init__(self, provider: StreamingAsrProvider) -> None:
        self._provider = provider
        self.capabilities = provider.capabilities

    async def open_stream(self) -> AsyncStreamingAsr:
        stream = await asyncio.to_thread(self._provider.create_stream)
        return _ThreadedAsyncAsrStream(stream)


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
