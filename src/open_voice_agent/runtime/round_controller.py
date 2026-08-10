"""Deterministic round lifecycle and stale-event isolation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from open_voice_agent.runtime.events import RoundEvent, RoundEventType, RoundState


class InvalidTransitionError(RuntimeError):
    """Raised when a round is moved through an invalid lifecycle transition."""


_ALLOWED_TRANSITIONS: dict[RoundState, frozenset[RoundState]] = {
    RoundState.CREATED: frozenset({RoundState.TRANSCRIBING, RoundState.THINKING}),
    RoundState.TRANSCRIBING: frozenset({RoundState.THINKING}),
    RoundState.THINKING: frozenset({RoundState.SPEAKING, RoundState.COMPLETED}),
    RoundState.SPEAKING: frozenset({RoundState.COMPLETED}),
    RoundState.COMPLETED: frozenset(),
    RoundState.INTERRUPTED: frozenset(),
    RoundState.FAILED: frozenset(),
}

_STATE_EVENTS: dict[RoundState, RoundEventType] = {
    RoundState.CREATED: RoundEventType.ROUND_STARTED,
    RoundState.TRANSCRIBING: RoundEventType.TRANSCRIPTION_STARTED,
    RoundState.THINKING: RoundEventType.TRANSCRIPT_FINAL,
    RoundState.SPEAKING: RoundEventType.FIRST_AUDIO,
    RoundState.COMPLETED: RoundEventType.ROUND_COMPLETED,
    RoundState.INTERRUPTED: RoundEventType.ROUND_INTERRUPTED,
    RoundState.FAILED: RoundEventType.ROUND_FAILED,
}


@dataclass(frozen=True, slots=True)
class RoundSnapshot:
    session_id: str
    round_id: str
    state: RoundState
    last_sequence: int


class RoundController:
    """Own one session's round lifecycle without owning provider or transport tasks."""

    def __init__(self, session_id: str) -> None:
        if not session_id:
            raise ValueError("session_id must not be empty")
        self._session_id = session_id
        self._active: RoundSnapshot | None = None
        self._rounds: dict[str, RoundSnapshot] = {}
        self._events: list[RoundEvent] = []
        self._next_sequence = 1
        self._stale_event_count = 0

    @property
    def active_round(self) -> RoundSnapshot | None:
        return self._active

    @property
    def events(self) -> tuple[RoundEvent, ...]:
        return tuple(self._events)

    @property
    def stale_event_count(self) -> int:
        return self._stale_event_count

    def get_round(self, round_id: str) -> RoundSnapshot | None:
        return self._rounds.get(round_id)

    def start_round(self, round_id: str) -> RoundSnapshot:
        if not round_id:
            raise ValueError("round_id must not be empty")
        if round_id in self._rounds:
            raise ValueError(f"round already exists: {round_id}")
        if self._active is not None:
            raise InvalidTransitionError(f"round {self._active.round_id} is still active")

        return self._record_state(round_id, RoundState.CREATED)

    def transition(
        self,
        round_id: str,
        target: RoundState,
        *,
        data: Mapping[str, Any] | None = None,
    ) -> RoundSnapshot:
        current = self._require_active(round_id)
        if target not in _ALLOWED_TRANSITIONS[current.state]:
            raise InvalidTransitionError(f"cannot move round {round_id} from {current.state.value} to {target.value}")
        return self._record_state(round_id, target, data=data)

    def interrupt(self, round_id: str, *, reason: str) -> RoundSnapshot:
        self._require_active(round_id)
        return self._record_state(round_id, RoundState.INTERRUPTED, data={"reason": reason})

    def fail(self, round_id: str, *, stage: str, error: str) -> RoundSnapshot:
        self._require_active(round_id)
        return self._record_state(round_id, RoundState.FAILED, data={"stage": stage, "error": error})

    def accepts_provider_event(self, round_id: str, *, source: str) -> bool:
        if self._active is not None and self._active.round_id == round_id:
            return True

        self._stale_event_count += 1
        state = self._rounds.get(round_id, RoundSnapshot(self._session_id, round_id, RoundState.FAILED, 0)).state
        self._append_event(round_id, RoundEventType.STALE_EVENT_REJECTED, state, {"source": source})
        return False

    def _require_active(self, round_id: str) -> RoundSnapshot:
        if self._active is None or self._active.round_id != round_id:
            raise InvalidTransitionError(f"round is not active: {round_id}")
        return self._active

    def _record_state(
        self,
        round_id: str,
        state: RoundState,
        *,
        data: Mapping[str, Any] | None = None,
    ) -> RoundSnapshot:
        event = self._append_event(round_id, _STATE_EVENTS[state], state, data or {})
        snapshot = RoundSnapshot(self._session_id, round_id, state, event.sequence)
        self._rounds[round_id] = snapshot
        self._active = None if state.is_terminal else snapshot
        return snapshot

    def _append_event(
        self,
        round_id: str,
        event_type: RoundEventType,
        state: RoundState,
        data: Mapping[str, Any],
    ) -> RoundEvent:
        event = RoundEvent(
            session_id=self._session_id,
            round_id=round_id,
            sequence=self._next_sequence,
            type=event_type,
            state=state,
            data=data,
        )
        self._next_sequence += 1
        self._events.append(event)
        return event
