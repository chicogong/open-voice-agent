"""Immutable construction and turn-policy configuration for agent sessions."""

from __future__ import annotations

from dataclasses import dataclass, field

from open_voice_agent.asr.model import StreamingAsrProvider
from open_voice_agent.runtime.providers import LLMProvider, TTSProvider


@dataclass(frozen=True, slots=True)
class TurnPolicy:
    """Session-owned behavior that is independent from acoustic endpointing."""

    allow_speech_interruptions: bool = True
    allow_turn_replacement: bool = True
    tts_sentence_max_chars: int = 80

    def __post_init__(self) -> None:
        if self.tts_sentence_max_chars <= 0:
            raise ValueError("tts_sentence_max_chars must be positive")


@dataclass(frozen=True, slots=True)
class AgentSessionConfig:
    """Stable, immutable settings for one logical conversation session."""

    session_id: str
    turn_policy: TurnPolicy = field(default_factory=TurnPolicy)
    own_providers: bool = False

    def __post_init__(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id must not be empty")


@dataclass(frozen=True, slots=True)
class AgentProviders:
    """Replaceable stage adapters supplied to an :class:`AgentSession`."""

    asr: StreamingAsrProvider | None = None
    llm: LLMProvider | None = None
    tts: TTSProvider | None = None

    def __post_init__(self) -> None:
        if self.tts is not None and self.llm is None:
            raise ValueError("tts requires an llm provider")
