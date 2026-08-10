"""Provider-neutral contracts consumed by the core runtime."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from open_voice_agent.runtime.audio import AudioFrame


class ASRProvider(Protocol):
    async def transcribe(self, audio: bytes) -> str:
        """Return the final transcript for one utterance."""


class LLMProvider(Protocol):
    def stream(self, transcript: str) -> AsyncIterator[str]:
        """Yield response text chunks in display and synthesis order."""


class TTSProvider(Protocol):
    def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        """Yield acknowledgeable audio frames for a text chunk."""

