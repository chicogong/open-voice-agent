import asyncio
import hashlib
import json
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

from open_voice_agent.asr import StreamingAsrFactoryAdapter, TranscriptUpdate
from open_voice_agent.evaluation import load_replay_manifest
from open_voice_agent.evaluation.replay_runner import (
    ManifestReplayRunner,
    load_replay_wave,
    replay_report_html,
    replay_report_json,
    replay_report_junit,
)
from open_voice_agent.runtime import AgentSession
from open_voice_agent.testing import FakeLLM
from open_voice_agent.vad.evaluation import VadSegment
from open_voice_agent.vad.frame import PcmFrame


class ScriptedAsr:
    def __init__(self, final_text: str | None) -> None:
        self._final_text = final_text

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        return None

    def finish(self) -> TranscriptUpdate | None:
        if self._final_text is None:
            return None
        return TranscriptUpdate(self._final_text, is_final=True)

    def reset(self) -> None:
        pass


def write_wave(path: Path) -> None:
    with wave.open(str(path), "wb") as target:
        target.setnchannels(2)
        target.setsampwidth(2)
        target.setframerate(48_000)
        target.writeframes((1_000).to_bytes(2, "little", signed=True) * 2 * 4_800)


def write_manifest(path: Path, audio: Path) -> None:
    digest = hashlib.sha256(audio.read_bytes()).hexdigest()
    payload = {
        "schema_version": 1,
        "corpus": {"name": "runner", "version": "1", "license": "CC0-1.0", "source": "test"},
        "cases": [
            {
                "id": "completed",
                "audio": {
                    "path": audio.name,
                    "sha256": digest,
                    "license": "CC0-1.0",
                    "source": "test",
                    "classification": "synthetic",
                    "redistribution_allowed": True,
                    "language": "en",
                },
                "tags": ["clean"],
                "expected": {
                    "outcome": "completed",
                    "transcript_contains": ["hello"],
                    "min_speech_segments": 1,
                },
            },
            {
                "id": "no-speech",
                "audio": {
                    "path": audio.name,
                    "sha256": digest,
                    "license": "CC0-1.0",
                    "source": "test",
                    "classification": "synthetic",
                    "redistribution_allowed": True,
                    "language": "en",
                },
                "tags": ["noisy"],
                "expected": {"outcome": "no_speech"},
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_manifest_runner_executes_wav_and_renders_all_report_formats(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    manifest_path = tmp_path / "manifest.json"
    write_wave(audio)
    write_manifest(manifest_path, audio)
    manifest = load_replay_manifest(manifest_path)

    def session_factory(case):
        text = "hello world" if case.id == "completed" else None

        async def emit(_: dict[str, object]) -> None:
            pass

        return AgentSession(
            case.id,
            asr=StreamingAsrFactoryAdapter(lambda: ScriptedAsr(text)),
            llm=FakeLLM(["answer"]),
            emit=emit,
        )

    report = asyncio.run(
        ManifestReplayRunner(
            manifest_path,
            manifest,
            session_factory,
            segment_counter=lambda frames: 1 if frames else 0,
            environment={"runner": "unit-test"},
        ).run()
    )

    assert report.passed == 2
    assert report.failed == 0
    assert report.cases[0].transcript == "hello world"
    assert report.cases[0].response_text == "answer"
    assert report.cases[0].processed_frames == 4
    assert report.cases[0].audio_duration_ms == 100
    json_report = json.loads(replay_report_json(report))
    assert json_report["summary"] == {"total": 2, "passed": 2, "failed": 0}
    junit = ET.fromstring(replay_report_junit(report))
    assert junit.attrib == {"name": "runner@1", "tests": "2", "failures": "0"}
    html_report = replay_report_html(report)
    assert "<!doctype html>" in html_report
    assert "2/2 passed" in html_report
    assert "hello world" in html_report


def test_manifest_runner_reports_expectation_failures(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    manifest_path = tmp_path / "manifest.json"
    write_wave(audio)
    write_manifest(manifest_path, audio)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["cases"] = [payload["cases"][0]]
    payload["cases"][0]["expected"]["transcript_contains"] = ["missing"]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = load_replay_manifest(manifest_path)

    async def emit(_: dict[str, object]) -> None:
        pass

    def session_factory(_):
        return AgentSession(
            "failure",
            asr=StreamingAsrFactoryAdapter(lambda: ScriptedAsr("hello")),
            llm=FakeLLM(["answer"]),
            emit=emit,
        )

    report = asyncio.run(ManifestReplayRunner(manifest_path, manifest, session_factory).run())

    assert report.failed == 1
    assert "does not contain 'missing'" in report.cases[0].failures[0]
    assert "no segment counter" in report.cases[0].failures[1]
    assert "<failure" in replay_report_junit(report)


def test_manifest_runner_aggregates_labeled_vad_quality(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    manifest_path = tmp_path / "manifest.json"
    write_wave(audio)
    write_manifest(manifest_path, audio)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["cases"] = [payload["cases"][0]]
    payload["cases"][0]["expected"]["speech_intervals_ms"] = [{"start_ms": 10, "end_ms": 70}]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = load_replay_manifest(manifest_path)

    async def emit(_: dict[str, object]) -> None:
        pass

    def session_factory(_):
        return AgentSession(
            "vad-quality",
            asr=StreamingAsrFactoryAdapter(lambda: ScriptedAsr("hello")),
            llm=FakeLLM(["answer"]),
            emit=emit,
        )

    report = asyncio.run(
        ManifestReplayRunner(
            manifest_path,
            manifest,
            session_factory,
            vad_segment_detector=lambda _: (
                VadSegment(start_ms=0, end_ms=90),
                VadSegment(start_ms=96, end_ms=100),
            ),
        ).run()
    )

    metrics = report.cases[0].vad_metrics
    assert metrics is not None
    assert metrics.speech_coverage == 1.0
    assert metrics.false_starts == 1
    assert metrics.false_positive_ms == 34
    assert metrics.onset_delays_ms == (-10,)
    assert metrics.endpoint_delays_ms == (20,)
    summary = report.as_dict()["summary"]
    assert summary["vad"]["endpoint_delay_ms"] == {  # type: ignore[index]
        "samples": 1,
        "p50": 20.0,
        "p95": 20.0,
        "p99": 20.0,
    }
    assert summary["vad"]["onset_delay_ms"]["p50"] == -10.0  # type: ignore[index]
    assert "coverage=1.000" in replay_report_html(report)


def test_manifest_runner_redacts_private_text_by_default(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    manifest_path = tmp_path / "manifest.json"
    write_wave(audio)
    write_manifest(manifest_path, audio)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["cases"] = [payload["cases"][0]]
    payload["cases"][0]["audio"]["classification"] = "private"
    payload["cases"][0]["audio"]["redistribution_allowed"] = False
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = load_replay_manifest(manifest_path)

    async def emit(_: dict[str, object]) -> None:
        pass

    def session_factory(_):
        return AgentSession(
            "private",
            asr=StreamingAsrFactoryAdapter(lambda: ScriptedAsr("hello private")),
            llm=FakeLLM(["private answer"]),
            emit=emit,
        )

    report = asyncio.run(
        ManifestReplayRunner(
            manifest_path,
            manifest,
            session_factory,
            segment_counter=lambda _: 1,
        ).run()
    )

    assert report.cases[0].passed is True
    assert report.cases[0].transcript == "[REDACTED_PRIVATE_TEXT]"
    assert report.cases[0].response_text == "[REDACTED_PRIVATE_TEXT]"
    serialized = replay_report_json(report)
    assert "hello private" not in serialized
    assert "private answer" not in serialized


def test_load_replay_wave_rejects_empty_or_non_pcm16_input(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
    try:
        load_replay_wave(empty)
    except ValueError as error:
        assert str(error) == "replay WAV contains no audio"
    else:
        raise AssertionError("empty WAV should fail")

    wrong_width = tmp_path / "wrong.wav"
    with wave.open(str(wrong_width), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(1)
        target.setframerate(16_000)
        target.writeframes(b"\x00" * 512)
    try:
        load_replay_wave(wrong_width)
    except ValueError as error:
        assert "PCM16" in str(error)
    else:
        raise AssertionError("non-PCM16 WAV should fail")
