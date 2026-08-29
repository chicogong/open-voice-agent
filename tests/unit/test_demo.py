import asyncio

from open_voice_agent.demo import (
    DEMO_AUDIO_DURATION_MS,
    DEMO_SAMPLE_RATE,
    DEMO_TRANSCRIPT,
    DemoEnergyVad,
    DemoLlmProvider,
    DemoStreamingAsr,
    DemoTtsProvider,
)
from open_voice_agent.runtime.providers import ConversationTurn
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame


def test_demo_vad_and_asr_are_deterministic() -> None:
    vad = DemoEnergyVad()
    quiet = PcmFrame(0, bytes(PCM_FRAME_BYTES))
    speech = PcmFrame(1, (10_000).to_bytes(2, "little", signed=True) * 512)
    asr = DemoStreamingAsr()

    assert vad.probability(quiet) == 0.01
    assert vad.probability(speech) == 0.9
    assert asr.accept(speech) is None
    assert asr.accept(speech).text == "你好"
    assert asr.finish().text == DEMO_TRANSCRIPT
    asr.reset()
    assert asr.accept(speech) is None
    assert vad.reset() is None


def test_demo_llm_marks_first_and_followup_turns() -> None:
    async def scenario() -> tuple[str, str]:
        provider = DemoLlmProvider()
        first = "".join([chunk async for chunk in provider.stream("hello")])
        followup = "".join(
            [
                chunk
                async for chunk in provider.stream_conversation(
                    (ConversationTurn("hello", first),),
                    "continue",
                )
            ]
        )
        return first, followup

    first, followup = asyncio.run(scenario())
    assert "Mock 演示" in first
    assert "同一连接" in followup


def test_demo_tts_emits_exact_pcm_duration() -> None:
    async def scenario():
        return [frame async for frame in DemoTtsProvider().synthesize("演示", round_id="round-1")]

    frame = asyncio.run(scenario())[0]
    expected_bytes = DEMO_SAMPLE_RATE * DEMO_AUDIO_DURATION_MS // 1_000 * 2
    assert frame.duration_ms == DEMO_AUDIO_DURATION_MS
    assert frame.sample_rate == DEMO_SAMPLE_RATE
    assert frame.channels == 1
    assert frame.sample_width == 2
    assert len(frame.payload) == expected_bytes
    assert any(frame.payload)
