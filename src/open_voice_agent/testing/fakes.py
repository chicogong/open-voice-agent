"""Fake providers with controllable delay and failure behavior."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.providers import CancellationMode, ProviderCapabilities, ProviderStage


class FakeASR:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=False,
        streaming_output=False,
        cancellation=CancellationMode.COOPERATIVE,
    )

    def __init__(self, transcript: str, *, delay_s: float = 0.0, error: Exception | None = None) -> None:
        self.transcript = transcript
        self.delay_s = delay_s
        self.error = error
        self.calls: list[bytes] = []

    async def transcribe(self, audio: bytes) -> str:
        self.calls.append(audio)
        await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return self.transcript


class FakeLLM:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    def __init__(self, chunks: list[str], *, delay_s: float = 0.0, error_after: int | None = None) -> None:
        self.chunks = chunks
        self.delay_s = delay_s
        self.error_after = error_after
        self.calls: list[str] = []

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        self.calls.append(transcript)
        for index, chunk in enumerate(self.chunks):
            if self.error_after == index:
                raise RuntimeError("fake LLM failure")
            await asyncio.sleep(self.delay_s)
            yield chunk


class FakeTTS:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        sample_rates=(24_000,),
    )

    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        duration_ms: int = 100,
        ignore_cancellation_once: bool = False,
    ) -> None:
        self.delay_s = delay_s
        self.duration_ms = duration_ms
        self.ignore_cancellation_once = ignore_cancellation_once
        self.calls: list[tuple[str, str]] = []
        self._next_frame = 1
        self._ignored_cancellation = False

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        self.calls.append((round_id, text))
        try:
            await asyncio.sleep(self.delay_s)
        except asyncio.CancelledError:
            if not self.ignore_cancellation_once or self._ignored_cancellation:
                raise
            self._ignored_cancellation = True
        frame_id = f"{round_id}:frame-{self._next_frame}"
        self._next_frame += 1
        yield AudioFrame(
            round_id=round_id,
            frame_id=frame_id,
            payload=text.encode(),
            duration_ms=self.duration_ms,
            text=text,
        )


class CollectingAudioSink:
    def __init__(self, *, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.frames: list[AudioFrame] = []

    async def __call__(self, frame: AudioFrame) -> None:
        await asyncio.sleep(self.delay_s)
        self.frames.append(frame)
