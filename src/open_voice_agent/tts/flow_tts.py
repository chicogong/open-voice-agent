"""Optional FlowTTS adapter with honest buffered-stream capability metadata."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Any, Protocol

from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.providers import CancellationMode, ProviderCapabilities, ProviderStage
from open_voice_agent.tts.sentences import normalize_speakable_text


class FlowTtsClient(Protocol):
    def synthesize_stream(self, options: Mapping[str, object]) -> Iterable[Mapping[str, object]]: ...


class FlowTtsBufferedProvider:
    """Adapt FlowTTS 0.1.x, which buffers its SSE response before iteration."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=False,
        streaming_output=False,
        cancellation=CancellationMode.NONE,
        languages=("zh", "en", "ja", "ko"),
        sample_rates=(24_000,),
    )

    def __init__(
        self,
        client: FlowTtsClient,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        volume: float = 1.0,
    ) -> None:
        if speed < 0.5 or speed > 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")
        if volume < 0.5 or volume > 2.0:
            raise ValueError("volume must be between 0.5 and 2.0")
        self._client = client
        self.voice = voice
        self.speed = speed
        self.volume = volume
        self.sample_rate = 24_000
        self._frame_ids = itertools.count(1)
        self._lock = asyncio.Lock()

    @classmethod
    def from_credentials(
        cls,
        *,
        secret_id: str,
        secret_key: str,
        sdk_app_id: int,
        region: str = "ap-beijing",
        voice: str | None = None,
        speed: float = 1.0,
        volume: float = 1.0,
    ) -> FlowTtsBufferedProvider:
        if not secret_id or not secret_key:
            raise ValueError("FlowTTS credentials must not be empty")
        if sdk_app_id <= 0:
            raise ValueError("sdk_app_id must be positive")
        try:
            from flow_tts import FlowTTS  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError("install the 'flow-tts' extra to use FlowTtsBufferedProvider") from error
        client: Any = FlowTTS(
            {
                "secret_id": secret_id,
                "secret_key": secret_key,
                "sdk_app_id": sdk_app_id,
                "region": region,
            }
        )
        return cls(client, voice=voice, speed=speed, volume=volume)

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        speakable = normalize_speakable_text(text)
        if not speakable:
            return
        options: dict[str, object] = {
            "text": speakable,
            "speed": self.speed,
            "volume": self.volume,
        }
        if self.voice is not None:
            options["voice"] = self.voice
        async with self._lock:
            chunks = await asyncio.to_thread(lambda: tuple(self._client.synthesize_stream(options)))
        audio_chunks: list[bytes] = []
        for chunk in chunks:
            payload = chunk.get("data")
            if chunk.get("type") == "audio" and isinstance(payload, bytes) and payload:
                audio_chunks.append(payload)
        if not audio_chunks:
            raise RuntimeError("FlowTTS produced no audio")
        for index, payload in enumerate(audio_chunks):
            frame_id = f"{round_id}:flow-tts-{next(self._frame_ids)}"
            duration_ms = max(1, round(len(payload) / 2 / self.sample_rate * 1000))
            yield AudioFrame(
                round_id=round_id,
                frame_id=frame_id,
                payload=payload,
                duration_ms=duration_ms,
                text=speakable if index == len(audio_chunks) - 1 else "",
                sample_rate=self.sample_rate,
            )
