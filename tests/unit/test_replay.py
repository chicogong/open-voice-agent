import asyncio

import pytest

from open_voice_agent.asr import StreamingAsrFactoryAdapter, TranscriptUpdate
from open_voice_agent.runtime import (
    AgentSession,
    AgentSessionReplay,
    ReplayTranscriptError,
    ReplayUtterance,
    RoundEventType,
)
from open_voice_agent.testing import FakeLLM, FakeTTS
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame


class ReplayAsr:
    def __init__(self, *, final_text: str | None = "replayed question") -> None:
        self.final_text = final_text
        self.sequences: list[int] = []

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        self.sequences.append(frame.sequence)
        if len(self.sequences) == 2:
            return TranscriptUpdate("partial", is_final=False)
        return None

    def finish(self) -> TranscriptUpdate | None:
        if self.final_text is None:
            return None
        return TranscriptUpdate(self.final_text, is_final=True)

    def reset(self) -> None:
        self.sequences.clear()


def frame(sequence: int) -> PcmFrame:
    return PcmFrame(sequence=sequence, data=bytes(PCM_FRAME_BYTES))


def test_replay_uses_agent_session_for_asr_response_and_playback() -> None:
    async def scenario() -> None:
        streams: list[ReplayAsr] = []
        audio = []

        def create_stream() -> ReplayAsr:
            stream = ReplayAsr()
            streams.append(stream)
            return stream

        async def emit(_: dict[str, object]) -> None:
            pass

        async def emit_audio(value) -> None:
            audio.append(value)

        session = AgentSession(
            "replay-session",
            asr=StreamingAsrFactoryAdapter(create_stream),
            llm=FakeLLM(["replayed ", "answer."]),
            tts=FakeTTS(duration_ms=120),
            emit=emit,
            emit_audio=emit_audio,
        )
        replay = AgentSessionReplay(session)

        result = await replay.run(
            ReplayUtterance(pre_roll=(frame(0), frame(1)), frames=(frame(2),))
        )

        assert streams[0].sequences == [0, 1, 2]
        assert [(item.text, item.is_final) for item in result.transcripts] == [
            ("partial", False),
            ("replayed question", True),
        ]
        assert result.response_text == "replayed answer."
        assert result.turn_id == 1
        assert result.playback.generated_frames == 1
        assert result.playback.sent_frames == 1
        assert len(audio) == 1
        assert [event.type for event in session.controller.events] == [
            RoundEventType.ROUND_STARTED,
            RoundEventType.TRANSCRIPTION_STARTED,
            RoundEventType.TRANSCRIPT_FINAL,
            RoundEventType.FIRST_AUDIO,
            RoundEventType.ROUND_COMPLETED,
        ]

    asyncio.run(scenario())


def test_replay_rejects_missing_final_transcript_without_starting_llm() -> None:
    async def scenario() -> None:
        llm = FakeLLM(["unused"])

        async def emit(_: dict[str, object]) -> None:
            pass

        session = AgentSession(
            "replay-empty",
            asr=StreamingAsrFactoryAdapter(lambda: ReplayAsr(final_text=None)),
            llm=llm,
            emit=emit,
        )

        with pytest.raises(ReplayTranscriptError, match="no final transcript"):
            await AgentSessionReplay(session).run(ReplayUtterance(frames=(frame(0),)))
        assert llm.calls == []

    asyncio.run(scenario())
