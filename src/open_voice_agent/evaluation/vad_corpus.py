"""Execute a labeled replay manifest as a standalone VAD benchmark."""

from __future__ import annotations

import html
import json
import platform
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from open_voice_agent.evaluation.replay_manifest import ReplayManifest, verify_replay_audio
from open_voice_agent.evaluation.replay_runner import load_replay_wave
from open_voice_agent.evaluation.vad_metrics import (
    VadQualityMetrics,
    evaluate_vad_segments,
    summarize_vad_quality,
)
from open_voice_agent.vad.evaluation import VadSegment, detect_frames
from open_voice_agent.vad.processor import VadProcessor


@dataclass(frozen=True, slots=True)
class VadCorpusCaseReport:
    case_id: str
    tags: tuple[str, ...]
    audio_duration_ms: int
    processed_frames: int
    inference_ms: float
    realtime_factor: float
    detected_intervals_ms: tuple[VadSegment, ...]
    metrics: VadQualityMetrics


@dataclass(frozen=True, slots=True)
class VadCorpusReport:
    schema_version: int
    corpus_name: str
    corpus_version: str
    generated_at: str
    environment: Mapping[str, str]
    cases: tuple[VadCorpusCaseReport, ...]

    def as_dict(self) -> dict[str, Any]:
        metrics = tuple(case.metrics for case in self.cases)
        return {
            "schema_version": self.schema_version,
            "corpus": {"name": self.corpus_name, "version": self.corpus_version},
            "generated_at": self.generated_at,
            "environment": dict(self.environment),
            "summary": summarize_vad_quality(metrics),
            "cases": [asdict(case) for case in self.cases],
        }


class VadCorpusRunner:
    """Benchmark one resettable VAD processor against fully labeled cases."""

    def __init__(
        self,
        manifest_path: Path,
        manifest: ReplayManifest,
        processor: VadProcessor,
        *,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        missing_labels = [
            case.id for case in manifest.cases if case.expected.speech_intervals_ms is None
        ]
        if missing_labels:
            joined = ", ".join(missing_labels)
            raise ValueError(f"VAD benchmark cases missing speech_intervals_ms: {joined}")
        self._manifest_path = manifest_path
        self._manifest = manifest
        self._processor = processor
        self._environment = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "hardware": platform.machine() or "unspecified",
        }
        self._environment.update(environment or {})

    def run(self) -> VadCorpusReport:
        cases: list[VadCorpusCaseReport] = []
        for case in self._manifest.cases:
            audio_path = verify_replay_audio(self._manifest_path, case.audio)
            frames, audio_duration_ms = load_replay_wave(audio_path)
            started = time.perf_counter()
            detected = detect_frames(frames, self._processor)
            inference_ms = (time.perf_counter() - started) * 1000
            reference = case.expected.speech_intervals_ms
            assert reference is not None  # checked before model execution
            cases.append(
                VadCorpusCaseReport(
                    case_id=case.id,
                    tags=case.tags,
                    audio_duration_ms=audio_duration_ms,
                    processed_frames=len(frames),
                    inference_ms=round(inference_ms, 3),
                    realtime_factor=round(inference_ms / audio_duration_ms, 6),
                    detected_intervals_ms=detected,
                    metrics=evaluate_vad_segments(reference, detected),
                )
            )
        return VadCorpusReport(
            schema_version=self._manifest.schema_version,
            corpus_name=self._manifest.corpus.name,
            corpus_version=self._manifest.corpus.version,
            generated_at=datetime.now(timezone.utc).isoformat(),
            environment=self._environment,
            cases=tuple(cases),
        )


def vad_corpus_report_json(report: VadCorpusReport) -> str:
    return json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n"


def vad_corpus_report_junit(report: VadCorpusReport) -> str:
    suite = ET.Element(
        "testsuite",
        name=f"vad:{report.corpus_name}@{report.corpus_version}",
        tests=str(len(report.cases)),
        failures="0",
    )
    properties = ET.SubElement(suite, "properties")
    for name, value in sorted(report.environment.items()):
        ET.SubElement(properties, "property", name=name, value=value)
    for case in report.cases:
        test = ET.SubElement(
            suite,
            "testcase",
            name=case.case_id,
            time=f"{case.inference_ms / 1000:.6f}",
        )
        output = ET.SubElement(test, "system-out")
        output.text = json.dumps(asdict(case), ensure_ascii=False)
    return ET.tostring(suite, encoding="unicode", xml_declaration=True) + "\n"


def vad_corpus_report_html(report: VadCorpusReport) -> str:
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(case.case_id)}</td>"
        f"<td>{html.escape(', '.join(case.tags))}</td>"
        f"<td>{case.metrics.speech_coverage:.3f}</td>"
        f"<td>{case.metrics.false_starts}</td>"
        f"<td>{case.metrics.missed_segments}</td>"
        f"<td>{case.metrics.false_positive_ms}</td>"
        f"<td>{html.escape(str(list(case.metrics.onset_delays_ms)))}</td>"
        f"<td>{html.escape(str(list(case.metrics.endpoint_delays_ms)))}</td>"
        f"<td>{case.inference_ms:.3f}</td>"
        "</tr>"
        for case in report.cases
    )
    summary = html.escape(json.dumps(report.as_dict()["summary"], ensure_ascii=False, indent=2))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>VAD benchmark — {html.escape(report.corpus_name)}</title>
<style>body{{font:15px system-ui;margin:2rem;color:#17212b}}table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ccd4dc;padding:.55rem;text-align:left}}pre{{background:#f5f7f9;padding:1rem}}</style>
</head><body><h1>{html.escape(report.corpus_name)} <small>{html.escape(report.corpus_version)}</small></h1>
<table><thead><tr><th>Case</th><th>Tags</th><th>Coverage</th><th>False starts</th><th>Misses</th>
<th>False positive ms</th><th>Onset delays ms</th><th>Endpoint delays ms</th><th>Inference ms</th></tr></thead>
<tbody>{rows}</tbody></table><h2>Aggregate</h2><pre>{summary}</pre></body></html>
"""
