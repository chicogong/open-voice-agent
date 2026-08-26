import asyncio

import pytest

from open_voice_agent.runtime.providers import CancellationMode
from open_voice_agent.tts.flow_tts import FlowTtsBufferedProvider


class Client:
    def __init__(self, chunks=None) -> None:
        self.chunks = chunks or [
            {"type": "audio", "data": b"\x00\x00" * 240},
            {"type": "audio", "data": b"\x01\x00" * 480},
            {"type": "end", "data": b""},
        ]
        self.calls = []

    def synthesize_stream(self, options):
        self.calls.append(options)
        return iter(self.chunks)


def test_flow_tts_adapts_buffered_pcm_without_claiming_true_streaming() -> None:
    client = Client()
    provider = FlowTtsBufferedProvider(client, voice="voice-1")

    async def run():
        return [frame async for frame in provider.synthesize("你好 👋。", round_id="round-1")]

    frames = asyncio.run(run())

    assert len(frames) == 2
    assert [frame.duration_ms for frame in frames] == [10, 20]
    assert frames[0].text == ""
    assert frames[1].text == "你好。"
    assert client.calls == [{"text": "你好。", "speed": 1.0, "volume": 1.0, "voice": "voice-1"}]
    assert provider.capabilities.streaming_output is False
    assert provider.capabilities.cancellation is CancellationMode.NONE


def test_flow_tts_rejects_empty_audio_response() -> None:
    provider = FlowTtsBufferedProvider(Client([{"type": "end", "data": b""}]))

    async def run():
        return [frame async for frame in provider.synthesize("你好", round_id="round")]

    with pytest.raises(RuntimeError, match="no audio"):
        asyncio.run(run())


@pytest.mark.parametrize("field,value", [("speed", 0.4), ("volume", 2.1)])
def test_flow_tts_validates_voice_controls(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        FlowTtsBufferedProvider(Client(), **{field: value})
