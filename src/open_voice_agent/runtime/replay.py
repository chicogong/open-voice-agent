"""Deterministic utterance replay through the public AgentSession core."""

from __future__ import annotations

from dataclasses import dataclass

from open_voice_agent.runtime.agent_session import (
    AgentSession,
    SessionProviderError,
    SessionTranscript,
)
from open_voice_agent.runtime.playback import PlaybackSnapshot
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
            update = self._session.accept_audio(frame)
            if update is not None:
                transcripts.append(update)
        try:
            final = self._session.finish_utterance()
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
