"""Deterministic utterance replay and event-driven multi-turn scenario runner."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import monotonic_ns

from open_voice_agent.runtime.agent_session import (
    AgentSession,
    SessionProviderError,
    SessionTranscript,
)
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.playback import PlaybackSnapshot
from open_voice_agent.runtime.providers import ConversationTurn
from open_voice_agent.runtime.turn_bridge import TurnAction
from open_voice_agent.vad.frame import PcmFrame


class ReplayTranscriptError(RuntimeError):
    """Raised when a replay utterance produces no final usable transcript."""


@dataclass(frozen=True, slots=True)
class ReplayUtterance:
    pre_roll: tuple[PcmFrame, ...] = ()
    frames: tuple[PcmFrame, ...] = ()


@dataclass(frozen=True, slots=True)
class ReplayResult:
    utterance_id: int
    transcripts: tuple[SessionTranscript, ...]
    turn_id: int
    response_text: str
    playback: PlaybackSnapshot


class AgentSessionReplay:
    """Feed canonical speech frames without introducing a second turn runtime."""

    def __init__(self, session: AgentSession) -> None:
        self._session = session

    async def run(self, utterance: ReplayUtterance) -> ReplayResult:
        await self._session.warmup()
        started = await self._session.start_utterance(utterance.pre_roll, reason="replay")
        transcripts = list(started.transcripts)
        for frame in utterance.frames:
            update = await self._session.accept_audio_async(frame)
            if update is not None:
                transcripts.append(update)
        try:
            final = await self._session.finish_utterance_async()
        except SessionProviderError as error:
            if str(error) == "ASR returned no final transcript":
                raise ReplayTranscriptError("replay produced no final transcript") from error
            raise
        if final is not None:
            transcripts.append(final)
        usable = next(
            (item for item in reversed(transcripts) if item.is_final and item.text.strip()),
            None,
        )
        if usable is None:
            raise ReplayTranscriptError("replay produced no final transcript")

        turn_id = await self._session.start_turn(usable.text)
        response_text = await self._session.wait_turn(turn_id)
        round_id = self._session.round_id_for_turn(turn_id)
        return ReplayResult(
            utterance_id=usable.utterance_id,
            transcripts=tuple(transcripts),
            turn_id=turn_id,
            response_text=response_text,
            playback=self._session.playback.snapshot(round_id),
        )


@dataclass(frozen=True, slots=True)
class FaultProfile:
    """Deterministic network/playback faults injected during scenario runs."""

    ack_delay_ms: int = 0
    skip_ack_after_frames: int | None = None

    def __post_init__(self) -> None:
        if self.ack_delay_ms < 0:
            raise ValueError("ack_delay_ms must be non-negative")
        if self.skip_ack_after_frames is not None and self.skip_ack_after_frames < 0:
            raise ValueError("skip_ack_after_frames must be non-negative")


@dataclass(frozen=True, slots=True)
class DynamicBargeIn:
    """Event-driven barge-in triggered relative to actual playback progress."""

    after_played_frames: int
    speech_ms: int = 260
    transcript: str = ""
    echo_likely: bool = False
    expected_action: TurnAction | None = None
    after_played_ms: int | None = None

    def __post_init__(self) -> None:
        if self.after_played_frames < 0:
            raise ValueError("after_played_frames must be non-negative")
        if self.speech_ms < 0:
            raise ValueError("speech_ms must be non-negative")
        if self.after_played_ms is not None and self.after_played_ms < 0:
            raise ValueError("after_played_ms must be non-negative")


@dataclass(frozen=True, slots=True)
class ScenarioTurn:
    """One turn in a deterministic multi-turn conversation scenario."""

    user_transcript: str
    barge_in: DynamicBargeIn | None = None
    faults: FaultProfile = FaultProfile()


@dataclass(frozen=True, slots=True)
class ScenarioTurnResult:
    turn_id: int
    round_id: str
    user_transcript: str
    response_text: str
    playback: PlaybackSnapshot
    barge_in_action: TurnAction | None
    cancel_latency_ms: float | None


@dataclass(frozen=True, slots=True)
class ScenarioReport:
    session_id: str
    turns: tuple[ScenarioTurnResult, ...]
    conversation_history: tuple[ConversationTurn, ...]
    stale_event_count: int
    passed: bool
    failures: tuple[str, ...]


class SessionScenarioRunner:
    """Run multi-turn scenarios with event-driven dynamic barge-in and fault injection.

    Unlike fixed-timestamp audio replay, ``DynamicBargeIn`` fires immediately after
    a deterministic count of confirmed-played frames so different LLM/TTS speeds
    are benchmarked under fair interruption conditions.
    """

    def __init__(self, session: AgentSession, *, audio_sink: list[AudioFrame] | None = None) -> None:
        self._session = session
        self._audio_sink = audio_sink

    async def run(self, turns: tuple[ScenarioTurn, ...] | list[ScenarioTurn]) -> ScenarioReport:
        await self._session.warmup()
        results: list[ScenarioTurnResult] = []
        failures: list[str] = []
        clock_ms = 1000

        for step in turns:
            barge_in_action: TurnAction | None = None
            cancel_latency_ms: float | None = None
            barge_in_fired = False
            acked_frames = 0
            acked_played_ms = 0
            ack_cursor = 0 if self._audio_sink is None else len(self._audio_sink)

            turn_id = await self._session.start_turn(step.user_transcript)
            round_id = self._session.round_id_for_turn(turn_id)

            while self._session.active_turn_id == turn_id:
                if self._audio_sink is not None and ack_cursor < len(self._audio_sink):
                    frame = self._audio_sink[ack_cursor]
                    ack_cursor += 1
                    if frame.round_id == round_id:
                        can_ack = (
                            step.faults.skip_ack_after_frames is None
                            or acked_frames < step.faults.skip_ack_after_frames
                        )
                        if can_ack:
                            if step.faults.ack_delay_ms > 0:
                                await asyncio.sleep(step.faults.ack_delay_ms / 1000.0)
                            if self._session.playback.snapshot(round_id).sent_frames > acked_frames:
                                await self._session.acknowledge_playback_started(turn_id, frame.frame_id)
                                await self._session.acknowledge_played(turn_id, frame.frame_id)
                                acked_frames += 1
                                acked_played_ms += frame.duration_ms

                        ms_ready = (
                            step.barge_in is not None
                            and (
                                step.barge_in.after_played_ms is None
                                or acked_played_ms >= step.barge_in.after_played_ms
                            )
                        )
                        if (
                            step.barge_in is not None
                            and not barge_in_fired
                            and acked_frames >= step.barge_in.after_played_frames
                            and ms_ready
                        ):
                            barge_in_fired = True
                            t0_ns = monotonic_ns()
                            await self._session.evaluate_turn(
                                now_ms=clock_ms,
                                speech_active=True,
                                echo_likely=step.barge_in.echo_likely,
                                transcript=step.barge_in.transcript or None,
                            )
                            clock_ms += max(1, step.barge_in.speech_ms)
                            directive = await self._session.evaluate_turn(
                                now_ms=clock_ms,
                                speech_active=True,
                                echo_likely=step.barge_in.echo_likely,
                                transcript=step.barge_in.transcript or None,
                            )
                            barge_in_action = directive.action
                            if directive.action is TurnAction.INTERRUPT:
                                cancel_latency_ms = round((monotonic_ns() - t0_ns) / 1_000_000.0, 3)
                            if (
                                step.barge_in.expected_action is not None
                                and directive.action is not step.barge_in.expected_action
                            ):
                                failures.append(
                                    f"turn {turn_id}: expected {step.barge_in.expected_action.value}, "
                                    f"got {directive.action.value}"
                                )
                            clock_ms += 100
                            continue
                await asyncio.sleep(0)

            # Drain any remaining frames produced right before completion (if not interrupted)
            snap = self._session.playback.snapshot(round_id)
            if not snap.interrupted and self._audio_sink is not None:
                while ack_cursor < len(self._audio_sink):
                    frame = self._audio_sink[ack_cursor]
                    ack_cursor += 1
                    if frame.round_id == round_id:
                        can_ack = (
                            step.faults.skip_ack_after_frames is None
                            or acked_frames < step.faults.skip_ack_after_frames
                        )
                        if can_ack:
                            await self._session.acknowledge_playback_started(turn_id, frame.frame_id)
                            await self._session.acknowledge_played(turn_id, frame.frame_id)
                            acked_frames += 1

            response_text = await self._session.wait_turn(turn_id)
            final_snap = self._session.playback.snapshot(round_id)
            if final_snap.played_ms > final_snap.sent_ms or final_snap.sent_ms > final_snap.generated_ms:
                failures.append(f"turn {turn_id}: playback ledger invariant violated")

            results.append(
                ScenarioTurnResult(
                    turn_id=turn_id,
                    round_id=round_id,
                    user_transcript=step.user_transcript,
                    response_text=response_text,
                    playback=final_snap,
                    barge_in_action=barge_in_action,
                    cancel_latency_ms=cancel_latency_ms,
                )
            )
            clock_ms += 500

        await self._session.wait_event_sink_idle()
        return ScenarioReport(
            session_id=self._session.session_id,
            turns=tuple(results),
            conversation_history=self._session.conversation_history,
            stale_event_count=self._session.controller.stale_event_count,
            passed=not failures,
            failures=tuple(failures),
        )
