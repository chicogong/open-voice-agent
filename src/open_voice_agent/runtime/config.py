"""Immutable construction and turn-policy configuration for agent sessions."""

from __future__ import annotations

from dataclasses import dataclass, field

from open_voice_agent.asr.model import AsyncStreamingAsrProvider, StreamingAsrProvider
from open_voice_agent.runtime.providers import (
    LLMProvider,
    StreamingInputTTSProvider,
    TTSProvider,
)


@dataclass(frozen=True, slots=True)
class TurnPolicy:
    """Session-owned behavior that is independent from acoustic endpointing."""

    allow_speech_interruptions: bool = True
    allow_turn_replacement: bool = True
    tts_sentence_max_chars: int = 80
    record_interrupted_played_history: bool = True
    max_tool_rounds: int = 3
    max_response_chars: int | None = None
    tool_timeout_s: float = 10.0
    tool_filler_delay_s: float = 0.25
    tool_filler_text: str | None = None
    knowledge_top_k: int = 3
    knowledge_timeout_s: float = 0.25
    memory_recall_limit: int = 5

    def __post_init__(self) -> None:
        if self.tts_sentence_max_chars <= 0:
            raise ValueError("tts_sentence_max_chars must be positive")
        if self.max_tool_rounds <= 0:
            raise ValueError("max_tool_rounds must be positive")
        if self.max_response_chars is not None and self.max_response_chars <= 0:
            raise ValueError("max_response_chars must be positive")
        if self.tool_timeout_s <= 0:
            raise ValueError("tool_timeout_s must be positive")
        if self.tool_filler_delay_s < 0:
            raise ValueError("tool_filler_delay_s must not be negative")
        if self.knowledge_top_k < 0:
            raise ValueError("knowledge_top_k must not be negative")
        if self.knowledge_timeout_s <= 0:
            raise ValueError("knowledge_timeout_s must be positive")
        if self.memory_recall_limit < 0:
            raise ValueError("memory_recall_limit must not be negative")


@dataclass(frozen=True, slots=True)
class SessionEventPrivacy:
    """Explicit opt-ins for sensitive values delivered to the event sink.

    User transcripts are never SessionEvent payloads. Played text and raw
    provider error messages are redacted unless their individual opt-in is set.
    """

    include_played_text: bool = False
    include_provider_error_message: bool = False


@dataclass(frozen=True, slots=True)
class AgentSessionConfig:
    """Stable, immutable settings for one logical conversation session."""

    session_id: str
    turn_policy: TurnPolicy = field(default_factory=TurnPolicy)
    own_providers: bool = False
    event_privacy: SessionEventPrivacy = field(default_factory=SessionEventPrivacy)
    conversation_history_turns: int = 6

    def __post_init__(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id must not be empty")
        if self.conversation_history_turns < 0:
            raise ValueError("conversation_history_turns must not be negative")


@dataclass(frozen=True, slots=True)
class AgentProviders:
    """Replaceable stage adapters supplied to an :class:`AgentSession`."""

    asr: StreamingAsrProvider | AsyncStreamingAsrProvider | None = None
    llm: LLMProvider | None = None
    tts: TTSProvider | StreamingInputTTSProvider | None = None

    def __post_init__(self) -> None:
        if self.tts is not None and self.llm is None:
            raise ValueError("tts requires an llm provider")
