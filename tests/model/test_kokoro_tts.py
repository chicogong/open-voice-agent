import asyncio
import os
import time
from pathlib import Path

import pytest

from open_voice_agent.tts import KokoroStreamingTts

MODEL_DIR = os.getenv("OVA_TTS_MODEL_DIR")
pytestmark = pytest.mark.tts_model


@pytest.mark.skipif(not MODEL_DIR, reason="OVA_TTS_MODEL_DIR is not set")
def test_real_kokoro_streams_faster_than_realtime_and_recovers_after_cancel() -> None:
    provider = KokoroStreamingTts.from_model_dir(Path(MODEL_DIR or ""), speaker_id=30)

    async def scenario() -> None:
        started = time.perf_counter()
        frames = [
            frame
            async for frame in provider.synthesize(
                "你好，我是开放语音助手，很高兴认识你。今天我们来测试流式语音合成。",
                round_id="complete",
            )
        ]
        elapsed = time.perf_counter() - started
        audio_s = sum(frame.duration_ms for frame in frames) / 1000
        assert frames
        assert frames[-1].text.endswith("流式语音合成。")
        assert elapsed / audio_s < 1

        stream = provider.synthesize(
            "这是一个需要被打断的长句子。" * 8,
            round_id="cancelled",
        )
        _ = await anext(stream)
        cancel_started = time.perf_counter()
        await stream.aclose()
        assert time.perf_counter() - cancel_started < 2

        recovery = [frame async for frame in provider.synthesize("下一轮正常。", round_id="recovery")]
        assert recovery
        assert recovery[-1].text == "下一轮正常。"

    asyncio.run(scenario())
