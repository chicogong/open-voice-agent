"""Zero-download providers for the explicit browser demonstration mode."""

from __future__ import annotations

import math
from array import array
from collections.abc import AsyncIterator

from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ConversationTurn,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.vad.frame import PcmFrame

DEMO_TRANSCRIPT = "你好，请介绍一下这个项目"
DEMO_SAMPLE_RATE = 24_000
DEMO_AUDIO_DURATION_MS = 500


class DemoEnergyVad:
    """Dependency-free energy gate used only by the explicit demo mode."""

    def probability(self, frame: PcmFrame) -> float:
        return 0.9 if frame.rms_dbfs > -35.0 else 0.01

    def reset(self) -> None:
        return None


class DemoStreamingAsr:
    """Deterministic transcript stream for exercising the browser pipeline."""

    def __init__(self) -> None:
        self._frames = 0
        self._partial_emitted = False

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        del frame
        self._frames += 1
        if self._frames >= 2 and not self._partial_emitted:
            self._partial_emitted = True
            return TranscriptUpdate("你好", is_final=False)
        return None

    def finish(self) -> TranscriptUpdate:
        return TranscriptUpdate(DEMO_TRANSCRIPT, is_final=True)

    def reset(self) -> None:
        self._frames = 0
        self._partial_emitted = False


class DemoLlmProvider:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        languages=("zh-CN",),
    )

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        del transcript
        for chunk in self._response(0):
            yield chunk

    async def stream_conversation(
        self,
        history: tuple[ConversationTurn, ...],
        transcript: str,
    ) -> AsyncIterator[str]:
        del transcript
        for chunk in self._response(len(history)):
            yield chunk

    @staticmethod
    def _response(previous_turns: int) -> tuple[str, ...]:
        if previous_turns:
            return (
                "这是同一连接中的后续演示。",
                "新一轮语音会打断旧回答，并隔离旧音频。",
            )
        return (
            "Open Voice Agent 是一个本地优先的实时语音 Agent 运行时。",
            "当前是零下载 Mock 演示，不代表真实模型或麦克风效果。",
        )


class DemoTtsProvider:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        languages=("zh-CN",),
        sample_rates=(DEMO_SAMPLE_RATE,),
    )

    def __init__(self) -> None:
        self._next_frame = 1

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        frame_id = f"{round_id}:demo-{self._next_frame}"
        self._next_frame += 1
        yield AudioFrame(
            round_id=round_id,
            frame_id=frame_id,
            payload=_demo_pcm(),
            duration_ms=DEMO_AUDIO_DURATION_MS,
            text=text,
            sample_rate=DEMO_SAMPLE_RATE,
        )


def _demo_pcm() -> bytes:
    """Return exactly 500 ms of audible, valid mono PCM16."""

    sample_count = DEMO_SAMPLE_RATE * DEMO_AUDIO_DURATION_MS // 1_000
    samples = array(
        "h",
        (
            round(2_200 * math.sin(2 * math.pi * 440 * index / DEMO_SAMPLE_RATE))
            for index in range(sample_count)
        ),
    )
    return samples.tobytes()
