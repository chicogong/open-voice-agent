import hashlib
import json
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from open_voice_agent.evaluation import load_replay_manifest
from open_voice_agent.evaluation.vad_corpus import (
    VadCorpusRunner,
    vad_corpus_report_html,
    vad_corpus_report_json,
    vad_corpus_report_junit,
)
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame
from open_voice_agent.vad.policy import AdaptiveVadConfig, AdaptiveVadPolicy
from open_voice_agent.vad.processor import VadProcessor


class ResettableScriptedModel:
    def __init__(self, probabilities: tuple[float, ...]) -> None:
        self._probabilities = probabilities
        self.reset()

    def probability(self, frame: PcmFrame) -> float:
        return next(self._iterator)

    def reset(self) -> None:
        self._iterator = iter(self._probabilities)


def write_corpus(tmp_path: Path, *, labeled: bool = True) -> Path:
    audio = tmp_path / "sample.wav"
    with wave.open(str(audio), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes(bytes(PCM_FRAME_BYTES * 4))
    expected: dict[str, object] = {"outcome": "completed"}
    if labeled:
        expected["speech_intervals_ms"] = [{"start_ms": 16, "end_ms": 96}]
    payload = {
        "schema_version": 1,
        "corpus": {
            "name": "vad-controls",
            "version": "1",
            "license": "CC0-1.0",
            "source": "unit test",
        },
        "cases": [
            {
                "id": "speech",
                "audio": {
                    "path": audio.name,
                    "sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
                    "license": "CC0-1.0",
                    "source": "unit test",
                    "classification": "synthetic",
                    "redistribution_allowed": True,
                    "language": "und",
                },
                "tags": ["synthetic", "clean"],
                "expected": expected,
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path


def processor() -> VadProcessor:
    return VadProcessor(
        ResettableScriptedModel((0.8, 0.8, 0.1, 0.1)),
        AdaptiveVadPolicy(
            AdaptiveVadConfig(
                start_window_ms=64,
                start_ratio=1.0,
                end_silence_ms=64,
                min_speech_ms=32,
                pre_roll_ms=32,
                min_snr_db=-200,
            )
        ),
    )


def test_vad_corpus_runner_executes_labels_and_renders_reports(tmp_path: Path) -> None:
    manifest_path = write_corpus(tmp_path)
    manifest = load_replay_manifest(manifest_path)

    report = VadCorpusRunner(
        manifest_path,
        manifest,
        processor(),
        environment={"profile": "unit-test"},
    ).run()

    assert report.cases[0].processed_frames == 4
    assert report.cases[0].metrics.speech_coverage == 1.0
    assert report.cases[0].metrics.false_positive_ms == 48
    assert report.cases[0].metrics.onset_delays_ms == (-16,)
    payload = json.loads(vad_corpus_report_json(report))
    assert payload["summary"]["labeled_cases"] == 1
    assert payload["environment"]["profile"] == "unit-test"
    junit = ET.fromstring(vad_corpus_report_junit(report))
    assert junit.attrib["failures"] == "0"
    assert "VAD benchmark" in vad_corpus_report_html(report)
    assert "speech" in vad_corpus_report_html(report)


def test_vad_corpus_runner_rejects_unlabeled_cases_before_model_execution(
    tmp_path: Path,
) -> None:
    manifest_path = write_corpus(tmp_path, labeled=False)
    manifest = load_replay_manifest(manifest_path)

    with pytest.raises(ValueError, match="missing speech_intervals_ms: speech"):
        VadCorpusRunner(manifest_path, manifest, processor())
