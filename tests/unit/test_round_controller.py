import pytest

from open_voice_agent.runtime.events import RoundEventType, RoundState
from open_voice_agent.runtime.round_controller import InvalidTransitionError, RoundController


def test_normal_round_lifecycle() -> None:
    controller = RoundController("session-1")

    controller.start_round("round-1")
    controller.transition("round-1", RoundState.TRANSCRIBING)
    controller.transition("round-1", RoundState.THINKING)
    controller.transition("round-1", RoundState.SPEAKING)
    completed = controller.transition("round-1", RoundState.COMPLETED)

    assert completed.state is RoundState.COMPLETED
    assert controller.active_round is None
    assert [event.sequence for event in controller.events] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    "state",
    [RoundState.CREATED, RoundState.TRANSCRIBING, RoundState.THINKING, RoundState.SPEAKING],
)
def test_interrupt_is_terminal_from_every_active_stage(state: RoundState) -> None:
    controller = RoundController("session-1")
    controller.start_round("round-1")

    if state is RoundState.TRANSCRIBING:
        controller.transition("round-1", state)
    elif state is RoundState.THINKING:
        controller.transition("round-1", state)
    elif state is RoundState.SPEAKING:
        controller.transition("round-1", RoundState.THINKING)
        controller.transition("round-1", state)

    interrupted = controller.interrupt("round-1", reason="user_speech")

    assert interrupted.state is RoundState.INTERRUPTED
    assert controller.active_round is None
    assert controller.events[-1].data == {"reason": "user_speech"}


def test_new_round_requires_previous_round_to_be_terminal() -> None:
    controller = RoundController("session-1")
    controller.start_round("round-1")

    with pytest.raises(InvalidTransitionError):
        controller.start_round("round-2")

    controller.interrupt("round-1", reason="superseded")
    assert controller.start_round("round-2").round_id == "round-2"


def test_late_provider_event_from_old_round_is_rejected() -> None:
    controller = RoundController("session-1")
    controller.start_round("round-1")
    controller.transition("round-1", RoundState.THINKING)
    controller.interrupt("round-1", reason="barge_in")
    controller.start_round("round-2")

    assert controller.accepts_provider_event("round-1", source="tts") is False
    assert controller.accepts_provider_event("round-2", source="asr") is True
    assert controller.stale_event_count == 1
    assert controller.events[-1].type is RoundEventType.STALE_EVENT_REJECTED


def test_terminal_round_cannot_transition_again() -> None:
    controller = RoundController("session-1")
    controller.start_round("round-1")
    controller.transition("round-1", RoundState.THINKING)
    controller.transition("round-1", RoundState.COMPLETED)

    with pytest.raises(InvalidTransitionError):
        controller.transition("round-1", RoundState.SPEAKING)


def test_invalid_transition_does_not_change_state_or_emit_event() -> None:
    controller = RoundController("session-1")
    created = controller.start_round("round-1")

    with pytest.raises(InvalidTransitionError):
        controller.transition("round-1", RoundState.SPEAKING)

    assert controller.active_round == created
    assert len(controller.events) == 1


def test_failed_round_records_stage_and_error() -> None:
    controller = RoundController("session-1")
    controller.start_round("round-1")

    failed = controller.fail("round-1", stage="llm", error="timeout")

    assert failed.state is RoundState.FAILED
    assert controller.get_round("round-1") == failed
    assert controller.events[-1].data == {"stage": "llm", "error": "timeout"}


def test_rejects_invalid_identifiers_and_duplicate_rounds() -> None:
    with pytest.raises(ValueError):
        RoundController("")

    controller = RoundController("session-1")
    with pytest.raises(ValueError):
        controller.start_round("")

    controller.start_round("round-1")
    controller.interrupt("round-1", reason="done")
    with pytest.raises(ValueError):
        controller.start_round("round-1")


def test_get_round_returns_none_for_unknown_round() -> None:
    controller = RoundController("session-1")

    assert controller.get_round("missing") is None


def test_unknown_provider_round_is_rejected_and_observable() -> None:
    controller = RoundController("session-1")

    assert controller.accepts_provider_event("unknown", source="llm") is False
    assert controller.stale_event_count == 1
    assert controller.events[-1].round_id == "unknown"
    assert controller.events[-1].state is RoundState.FAILED
