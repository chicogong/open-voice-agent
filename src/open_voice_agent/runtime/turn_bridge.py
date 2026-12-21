"""Replaceable causal turn-taking bridge and optional TurnPilot adapter.

Open Voice Agent remains the sole owner of session lifecycle, round identity,
cancellation scopes, playback ledgers, and transport I/O. A ``TurnDecisionEngine``
only observes causal VAD, transcript, semantic, and assistant playback signals and
returns a side-effect-free ``TurnDirective``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class TurnAction(str, Enum):
    """Canonical side-effect-free turn directives emitted by a decision engine."""

    WAIT = "wait"
    COMMIT = "commit"
    INTERRUPT = "interrupt"
    BACKCHANNEL = "backchannel"
    CLARIFY = "clarify"
    NUDGE = "nudge"
    IGNORE = "ignore"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class TurnDirective:
    """Immutable causal turn decision bound to a host round."""

    session_id: str
    round_id: str
    action: TurnAction
    reason: str
    decided_at_ms: int
    engine: str
    expires_at_ms: int | None = None
    is_current: bool = True


@runtime_checkable
class TurnDecisionEngine(Protocol):
    """Replaceable causal turn-taking engine interface."""

    def begin_turn(self, session_id: str, round_id: str, *, now_ms: int) -> None:
        """Bind causal observations to a host-owned session and round."""

    def on_vad(
        self,
        now_ms: int,
        *,
        speech_active: bool,
        echo_likely: bool = False,
    ) -> None:
        """Record a causal acoustic VAD frame observation."""

    def on_transcript(
        self,
        now_ms: int,
        text: str,
        *,
        is_final: bool = False,
        revision: int | None = None,
    ) -> None:
        """Record a causal partial or final ASR transcript update."""

    def on_semantic(
        self,
        now_ms: int,
        *,
        complete_probability: float,
        backchannel_probability: float = 0.0,
        clarification_probability: float = 0.0,
    ) -> None:
        """Record an optional semantic end-of-turn probability observation."""

    def on_assistant_state(
        self,
        now_ms: int,
        *,
        speaking: bool,
        tool_running: bool = False,
    ) -> None:
        """Record whether the assistant is currently playing audio or running a tool."""

    def evaluate(self, now_ms: int, *, input_backlogged: bool = False) -> TurnDirective:
        """Return a side-effect-free ``TurnDirective`` for the active turn."""


_DEFAULT_BACKCHANNELS: frozenset[str] = frozenset(
    {
        "嗯",
        "嗯嗯",
        "对",
        "对对",
        "好",
        "好的",
        "是的",
        "明白",
        "哦",
        "ok",
        "okay",
        "yeah",
        "yep",
        "uh-huh",
        "mm-hmm",
        "right",
        "got it",
    }
)


@dataclass(frozen=True, slots=True)
class LocalRuleTurnConfig:
    """Thresholds for the built-in zero-dependency local turn engine."""

    min_pause_commit_ms: int = 500
    semantic_commit_threshold: float = 0.78
    semantic_fast_pause_ms: int = 240
    barge_in_grace_ms: int = 220
    backchannel_max_speech_ms: int = 450
    decision_ttl_ms: int = 400


class LocalRuleTurnEngine:
    """Zero-dependency causal fallback engine with pause, grace, and backchannel rules."""

    def __init__(self, config: LocalRuleTurnConfig | None = None) -> None:
        self.config = config or LocalRuleTurnConfig()
        self._session_id: str | None = None
        self._round_id: str | None = None
        self._speech_active = False
        self._echo_likely = False
        self._speech_started_ms: int | None = None
        self._pause_started_ms: int | None = None
        self._last_speech_ms = 0
        self._last_vad_ms: int | None = None
        self._assistant_speaking = False
        self._tool_running = False
        self._transcript = ""
        self._transcript_final = False
        self._semantic_complete: float | None = None
        self._semantic_backchannel: float = 0.0

    def begin_turn(self, session_id: str, round_id: str, *, now_ms: int) -> None:
        if not session_id.strip() or not round_id.strip():
            raise ValueError("session_id and round_id must be non-empty")
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        self._session_id = session_id
        self._round_id = round_id
        self._speech_active = False
        self._echo_likely = False
        self._speech_started_ms = None
        self._pause_started_ms = None
        self._last_speech_ms = 0
        self._last_vad_ms = now_ms
        self._transcript = ""
        self._transcript_final = False
        self._semantic_complete = None
        self._semantic_backchannel = 0.0

    def on_vad(
        self,
        now_ms: int,
        *,
        speech_active: bool,
        echo_likely: bool = False,
    ) -> None:
        self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        if self._last_vad_ms is not None and now_ms < self._last_vad_ms:
            return
        self._echo_likely = echo_likely
        if speech_active:
            if not self._speech_active:
                self._speech_started_ms = now_ms
            self._speech_active = True
            self._pause_started_ms = None
            if self._speech_started_ms is not None:
                self._last_speech_ms = max(0, now_ms - self._speech_started_ms)
        else:
            if self._speech_active and self._speech_started_ms is not None:
                self._last_speech_ms = max(0, now_ms - self._speech_started_ms)
                self._pause_started_ms = now_ms
            self._speech_active = False
            self._speech_started_ms = None
        self._last_vad_ms = now_ms

    def on_transcript(
        self,
        now_ms: int,
        text: str,
        *,
        is_final: bool = False,
        revision: int | None = None,
    ) -> None:
        del revision
        self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        self._transcript = text.strip()
        self._transcript_final = is_final

    def on_semantic(
        self,
        now_ms: int,
        *,
        complete_probability: float,
        backchannel_probability: float = 0.0,
        clarification_probability: float = 0.0,
    ) -> None:
        del now_ms, clarification_probability
        self._require_turn()
        self._semantic_complete = complete_probability
        self._semantic_backchannel = backchannel_probability

    def on_assistant_state(
        self,
        now_ms: int,
        *,
        speaking: bool,
        tool_running: bool = False,
    ) -> None:
        del now_ms
        self._assistant_speaking = speaking
        self._tool_running = tool_running

    def evaluate(self, now_ms: int, *, input_backlogged: bool = False) -> TurnDirective:
        session_id, round_id = self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        expires = now_ms + self.config.decision_ttl_ms

        if input_backlogged:
            return TurnDirective(
                session_id=session_id,
                round_id=round_id,
                action=TurnAction.WAIT,
                reason="input_backlogged",
                decided_at_ms=now_ms,
                expires_at_ms=expires,
                engine="local-rule",
            )

        speech_ms = (
            max(0, now_ms - self._speech_started_ms)
            if self._speech_active and self._speech_started_ms is not None
            else self._last_speech_ms
        )
        normalized = self._transcript.lower().strip(" .,!?。，！？")

        if self._assistant_speaking:
            if self._echo_likely:
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.IGNORE,
                    reason="echo_likely_during_playback",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine="local-rule",
                )
            if (
                normalized in _DEFAULT_BACKCHANNELS
                or self._semantic_backchannel >= 0.75
            ) and speech_ms <= self.config.backchannel_max_speech_ms:
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.BACKCHANNEL,
                    reason="short_backchannel_during_playback",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine="local-rule",
                )
            if self._speech_active and speech_ms >= self.config.barge_in_grace_ms:
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.INTERRUPT,
                    reason="sustained_user_barge_in",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine="local-rule",
                )
            return TurnDirective(
                session_id=session_id,
                round_id=round_id,
                action=TurnAction.WAIT,
                reason="barge_in_grace_window",
                decided_at_ms=now_ms,
                expires_at_ms=expires,
                engine="local-rule",
            )

        if self._speech_active:
            return TurnDirective(
                session_id=session_id,
                round_id=round_id,
                action=TurnAction.WAIT,
                reason="user_speaking",
                decided_at_ms=now_ms,
                expires_at_ms=expires,
                engine="local-rule",
            )

        pause_ms = (
            max(0, now_ms - self._pause_started_ms)
            if self._pause_started_ms is not None
            else 0
        )
        if self._transcript and (
            (
                self._semantic_complete is not None
                and self._semantic_complete >= self.config.semantic_commit_threshold
                and pause_ms >= self.config.semantic_fast_pause_ms
            )
            or pause_ms >= self.config.min_pause_commit_ms
        ):
            reason = (
                "semantic_turn_complete"
                if self._semantic_complete is not None
                and self._semantic_complete >= self.config.semantic_commit_threshold
                else "acoustic_pause_threshold"
            )
            return TurnDirective(
                session_id=session_id,
                round_id=round_id,
                action=TurnAction.COMMIT,
                reason=reason,
                decided_at_ms=now_ms,
                expires_at_ms=expires,
                engine="local-rule",
            )

        return TurnDirective(
            session_id=session_id,
            round_id=round_id,
            action=TurnAction.WAIT,
            reason="awaiting_pause_or_transcript",
            decided_at_ms=now_ms,
            expires_at_ms=expires,
            engine="local-rule",
        )

    def _require_turn(self) -> tuple[str, str]:
        if self._session_id is None or self._round_id is None:
            raise RuntimeError("begin_turn(session_id, round_id, now_ms=...) must be called first")
        return self._session_id, self._round_id


def _map_turnpilot_kind(kind_value: str) -> TurnAction:
    normalized = kind_value.lower()
    if "commit" in normalized or "respond" in normalized or "end_turn" in normalized:
        return TurnAction.COMMIT
    if "yield" in normalized or "interrupt" in normalized or "barge" in normalized or "stop" in normalized:
        return TurnAction.INTERRUPT
    if "backchannel" in normalized:
        return TurnAction.BACKCHANNEL
    if "clarif" in normalized:
        return TurnAction.CLARIFY
    if "nudge" in normalized:
        return TurnAction.NUDGE
    if "ignore" in normalized or "suppress" in normalized:
        return TurnAction.IGNORE
    return TurnAction.WAIT


class TurnPilotBridgeAdapter:
    """Optional zero-coupling adapter around ``turnpilot.adapters.bridge.TurnBridge``.

    Lazily imports ``turnpilot`` at runtime so ``open-voice-agent`` retains zero hard
    dependencies on TurnPilot while supporting full causal decision delegation when
    TurnPilot is installed or supplied via ``bridge``.
    """

    def __init__(self, bridge: Any | None = None) -> None:
        if bridge is not None:
            self._bridge = bridge
        else:
            try:
                from turnpilot.adapters.bridge import TurnBridge
            except ImportError as exc:  # pragma: no cover - optional dependency path
                raise ImportError(
                    "turnpilot is not installed; install turnpilot or use LocalRuleTurnEngine"
                ) from exc
            self._bridge = TurnBridge()
        self._session_id: str | None = None
        self._round_id: str | None = None
        self._epoch = 0

    @classmethod
    def is_available(cls) -> bool:
        try:
            import turnpilot.adapters.bridge  # noqa: F401
        except ImportError:
            return False
        return True

    def begin_turn(self, session_id: str, round_id: str, *, now_ms: int) -> None:
        from turnpilot.models import TurnRef

        self._session_id = session_id
        self._round_id = round_id
        self._epoch += 1
        ref = TurnRef(session_id=session_id, turn_id=round_id, generation=self._epoch)
        self._bridge.begin_turn(ref, now_ms=now_ms)

    def on_vad(
        self,
        now_ms: int,
        *,
        speech_active: bool,
        echo_likely: bool = False,
    ) -> None:
        self._bridge.on_vad(
            now_ms,
            speech_active=speech_active,
            echo_likely=echo_likely,
        )

    def on_transcript(
        self,
        now_ms: int,
        text: str,
        *,
        is_final: bool = False,
        revision: int | None = None,
    ) -> None:
        self._bridge.on_transcript(now_ms, text, is_final=is_final, revision=revision)

    def on_semantic(
        self,
        now_ms: int,
        *,
        complete_probability: float,
        backchannel_probability: float = 0.0,
        clarification_probability: float = 0.0,
    ) -> None:
        self._bridge.on_semantic(
            now_ms,
            complete_probability=complete_probability,
            backchannel_probability=backchannel_probability,
            clarification_probability=clarification_probability,
        )

    def on_assistant_state(
        self,
        now_ms: int,
        *,
        speaking: bool,
        tool_running: bool = False,
    ) -> None:
        self._bridge.on_assistant_state(
            now_ms,
            speaking=speaking,
            tool_running=tool_running,
        )

    def evaluate(self, now_ms: int, *, input_backlogged: bool = False) -> TurnDirective:
        if self._session_id is None or self._round_id is None:
            raise RuntimeError("begin_turn(session_id, round_id, now_ms=...) must be called first")
        snap = self._bridge.snapshot(now_ms, input_backlogged=input_backlogged)
        decision = snap.decision
        kind_val = getattr(decision.kind, "value", str(decision.kind))
        return TurnDirective(
            session_id=self._session_id,
            round_id=self._round_id,
            action=_map_turnpilot_kind(kind_val),
            reason=str(decision.reason),
            decided_at_ms=int(decision.decided_at_ms),
            expires_at_ms=int(decision.expires_at_ms),
            engine="turnpilot",
            is_current=bool(snap.is_current),
        )
