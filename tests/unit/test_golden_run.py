import asyncio
import wave
from pathlib import Path

from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.golden_run import execute_golden_run
from open_voice_agent.runtime import AgentProviders
from open_voice_agent.runtime.providers import CancellationMode, ProviderCapabilities, ProviderStage
from open_voice_agent.testing import FakeLLM, FakeTTS


class _FinalAsrStream:
    def accept(self, frame):
        return None

    def finish(self):
        return TranscriptUpdate("你好", is_final=True)

    def reset(self):
        pass


class _FinalAsr:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.ASR,
        streaming_input=True,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        sample_rates=(16_000,),
    )

    def create_stream(self):
        return _FinalAsrStream()


def _write_input(path: Path) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(b"\x00\x00" * 1_024)


def test_golden_run_proves_one_complete_software_turn(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    output_path = tmp_path / "evidence" / "output.wav"
    _write_input(input_path)

    report = asyncio.run(
        execute_golden_run(
            audio_path=input_path,
            output_path=output_path,
            providers=AgentProviders(
                asr=_FinalAsr(),
                llm=FakeLLM(["你好，", "很高兴见到你。"]),
                tts=FakeTTS(duration_ms=120),
            ),
            provider_names={"asr": "fake-asr", "llm": "fake-llm", "tts": "fake-tts"},
        )
    )

    assert report.status == "PASS"
    assert report.engine == "cascade"
    assert report.transcript == "你好"
    assert report.response == "你好，很高兴见到你。"
    assert report.generated_frames == report.sent_frames == report.played_frames == 1
    assert report.output_duration_ms > 0
    assert output_path.is_file()
    assert "physical microphone" in report.evidence_boundary
