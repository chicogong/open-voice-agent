"""Execute replay manifests through AgentSession and render portable reports."""

from __future__ import annotations

import html
import json
import platform
import time
import wave
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.evaluation.replay_manifest import (
    ReplayCase,
    ReplayManifest,
    ReplayOutcome,
    verify_replay_audio,
)
from open_voice_agent.evaluation.vad_metrics import (
    VadQualityMetrics,
    evaluate_vad_segments,
    percentile,
)
from open_voice_agent.runtime.agent_session import AgentSession
from open_voice_agent.runtime.replay import AgentSessionReplay, ReplayTranscriptError, ReplayUtterance
from open_voice_agent.vad.evaluation import VadSegment
from open_voice_agent.vad.frame import PcmFrame

SessionFactory = Callable[[ReplayCase], AgentSession]
SpeechSegmentCounter = Callable[[tuple[PcmFrame, ...]], int]
VadSegmentDetector = Callable[[tuple[PcmFrame, ...]], tuple[VadSegment, ...]]


@dataclass(frozen=True, slots=True)
class ReplayCaseReport:
    case_id: str
    passed: bool
    expected_outcome: ReplayOutcome
    actual_outcome: ReplayOutcome
    transcript: str
    response_text: str
    audio_duration_ms: int
    processed_frames: int
    speech_segments: int | None
    vad_metrics: VadQualityMetrics | None
    execution_ms: float
    execution_error: str | None
    failures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReplaySuiteReport:
    schema_version: int
    corpus_name: str
    corpus_version: str
    generated_at: str
    environment: Mapping[str, str]
    cases: tuple[ReplayCaseReport, ...]

    @property
    def passed(self) -> int:
        return sum(case.passed for case in self.cases)

    @property
    def failed(self) -> int:
        return len(self.cases) - self.passed

    def as_dict(self) -> dict[str, object]:
        summary: dict[str, object] = {
            "total": len(self.cases),
            "passed": self.passed,
            "failed": self.failed,
        }
        if (vad_summary := self.vad_summary()) is not None:
            summary["vad"] = vad_summary
        return {
            "schema_version": self.schema_version,
            "corpus": {"name": self.corpus_name, "version": self.corpus_version},
            "generated_at": self.generated_at,
            "environment": dict(self.environment),
            "summary": summary,
            "cases": [asdict(case) for case in self.cases],
        }

    def vad_summary(self) -> dict[str, object] | None:
        labeled = tuple(case.vad_metrics for case in self.cases if case.vad_metrics is not None)
        if not labeled:
            return None
        reference_ms = sum(item.reference_speech_ms for item in labeled)
        overlap_ms = sum(item.overlap_ms for item in labeled)
        endpoint_delays = tuple(delay for item in labeled for delay in item.endpoint_delays_ms)
        return {
            "labeled_cases": len(labeled),
            "reference_segments": sum(item.reference_segments for item in labeled),
            "detected_segments": sum(item.detected_segments for item in labeled),
            "false_starts": sum(item.false_starts for item in labeled),
            "missed_segments": sum(item.missed_segments for item in labeled),
            "speech_coverage": overlap_ms / reference_ms if reference_ms else 1.0,
            "false_positive_ms": sum(item.false_positive_ms for item in labeled),
            "endpoint_delay_ms": {
                "samples": len(endpoint_delays),
                "p50": percentile(endpoint_delays, 0.50),
                "p95": percentile(endpoint_delays, 0.95),
                "p99": percentile(endpoint_delays, 0.99),
            },
        }


class ManifestReplayRunner:
    """Run every verified manifest case through a fresh AgentSession."""

    def __init__(
        self,
        manifest_path: Path,
        manifest: ReplayManifest,
        session_factory: SessionFactory,
        *,
        segment_counter: SpeechSegmentCounter | None = None,
        vad_segment_detector: VadSegmentDetector | None = None,
        environment: Mapping[str, str] | None = None,
        include_private_text: bool = False,
    ) -> None:
        self._manifest_path = manifest_path
        self._manifest = manifest
        self._session_factory = session_factory
        self._segment_counter = segment_counter
        self._vad_segment_detector = vad_segment_detector
        self._include_private_text = include_private_text
        self._environment = _default_environment()
        self._environment.update(environment or {})

    async def run(self) -> ReplaySuiteReport:
        reports = []
        for case in self._manifest.cases:
            reports.append(await self._run_case(case))
        return ReplaySuiteReport(
            schema_version=self._manifest.schema_version,
            corpus_name=self._manifest.corpus.name,
            corpus_version=self._manifest.corpus.version,
            generated_at=datetime.now(timezone.utc).isoformat(),
            environment=self._environment,
            cases=tuple(reports),
        )

    async def _run_case(self, case: ReplayCase) -> ReplayCaseReport:
        started = time.perf_counter()
        transcript = ""
        response_text = ""
        processed_frames = 0
        audio_duration_ms = 0
        speech_segments: int | None = None
        vad_metrics: VadQualityMetrics | None = None
        actual_outcome: ReplayOutcome = "failure"
        execution_error: str | None = None
        session: AgentSession | None = None
        try:
            audio_path = verify_replay_audio(self._manifest_path, case.audio)
            frames, audio_duration_ms = load_replay_wave(audio_path)
            processed_frames = len(frames)
            if self._vad_segment_detector is not None:
                detected_segments = self._vad_segment_detector(frames)
                speech_segments = len(detected_segments)
                if case.expected.speech_intervals_ms is not None:
                    vad_metrics = evaluate_vad_segments(
                        case.expected.speech_intervals_ms,
                        detected_segments,
                    )
            elif self._segment_counter is not None:
                speech_segments = self._segment_counter(frames)
            session = self._session_factory(case)
            result = await AgentSessionReplay(session).run(ReplayUtterance(frames=frames))
            transcript = next(
                (item.text for item in reversed(result.transcripts) if item.is_final),
                "",
            )
            response_text = result.response_text
            actual_outcome = "interrupted" if result.playback.interrupted else "completed"
        except ReplayTranscriptError as error:
            actual_outcome = "no_speech"
            execution_error = str(error)
        except Exception as error:
            actual_outcome = "failure"
            execution_error = str(error)
        finally:
            if session is not None:
                try:
                    await session.close()
                except Exception as error:
                    actual_outcome = "failure"
                    execution_error = f"session close failed: {error}"

        redact_private = (
            case.audio.classification == "private" and not self._include_private_text
        )
        failures = list(
            _evaluate_case(
                case,
                actual_outcome,
                transcript,
                speech_segments,
                redact_details=redact_private,
            )
        )
        if execution_error is not None and actual_outcome not in {"failure", "no_speech"}:
            failures.append(
                "[REDACTED_PRIVATE_ERROR]" if redact_private else execution_error
            )
        return ReplayCaseReport(
            case_id=case.id,
            passed=not failures,
            expected_outcome=case.expected.outcome,
            actual_outcome=actual_outcome,
            transcript="[REDACTED_PRIVATE_TEXT]" if redact_private and transcript else transcript,
            response_text=(
                "[REDACTED_PRIVATE_TEXT]"
                if redact_private and response_text
                else response_text
            ),
            audio_duration_ms=audio_duration_ms,
            processed_frames=processed_frames,
            speech_segments=speech_segments,
            vad_metrics=vad_metrics,
            execution_ms=round((time.perf_counter() - started) * 1000, 3),
            execution_error=(
                "[REDACTED_PRIVATE_ERROR]"
                if redact_private and execution_error
                else execution_error
            ),
            failures=tuple(failures),
        )


def load_replay_wave(path: Path) -> tuple[tuple[PcmFrame, ...], int]:
    """Normalize an uncompressed PCM16 WAV into canonical 16kHz frames."""
    try:
        with wave.open(str(path), "rb") as source:
            if source.getcomptype() != "NONE" or source.getsampwidth() != 2:
                raise ValueError("replay WAV must be uncompressed PCM16")
            sample_rate = source.getframerate()
            channels = source.getnchannels()
            total_samples = source.getnframes()
            normalizer = StreamingPcmNormalizer(PcmInputFormat(sample_rate, channels, 2))
            frames: list[PcmFrame] = []
            while chunk := source.readframes(4096):
                frames.extend(normalizer.push(chunk))
            frames.extend(normalizer.flush(pad=True))
    except (OSError, wave.Error) as error:
        raise ValueError(f"cannot read replay WAV: {error}") from error
    if not frames:
        raise ValueError("replay WAV contains no audio")
    return tuple(frames), round(total_samples / sample_rate * 1000)


def replay_report_json(report: ReplaySuiteReport) -> str:
    return json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n"


def replay_report_junit(report: ReplaySuiteReport) -> str:
    suite = ET.Element(
        "testsuite",
        name=f"{report.corpus_name}@{report.corpus_version}",
        tests=str(len(report.cases)),
        failures=str(report.failed),
    )
    properties = ET.SubElement(suite, "properties")
    for name, value in sorted(report.environment.items()):
        ET.SubElement(properties, "property", name=name, value=value)
    for case in report.cases:
        test = ET.SubElement(
            suite,
            "testcase",
            name=case.case_id,
            time=f"{case.execution_ms / 1000:.6f}",
        )
        if not case.passed:
            failure = ET.SubElement(test, "failure", message="; ".join(case.failures))
            failure.text = "\n".join(case.failures)
        output = ET.SubElement(test, "system-out")
        output.text = json.dumps(asdict(case), ensure_ascii=False)
    return ET.tostring(suite, encoding="unicode", xml_declaration=True) + "\n"


def replay_report_html(report: ReplaySuiteReport) -> str:
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(case.case_id)}</td>"
        f"<td class={'pass' if case.passed else 'fail'}>{'PASS' if case.passed else 'FAIL'}</td>"
        f"<td>{html.escape(case.expected_outcome)}</td>"
        f"<td>{html.escape(case.actual_outcome)}</td>"
        f"<td>{html.escape(case.transcript)}</td>"
        f"<td>{_format_vad_metrics(case.vad_metrics)}</td>"
        f"<td>{case.execution_ms:.3f}</td>"
        f"<td>{html.escape('; '.join(case.failures) or case.execution_error or '')}</td>"
        "</tr>"
        for case in report.cases
    )
    data = html.escape(replay_report_json(report))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Replay report — {html.escape(report.corpus_name)}</title>
<style>body{{font:15px system-ui;margin:2rem;color:#17212b}}table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ccd4dc;padding:.55rem;text-align:left;vertical-align:top}}.pass{{color:#08783e}}
.fail{{color:#b42318}}pre{{white-space:pre-wrap;background:#f5f7f9;padding:1rem}}</style></head><body>
<h1>{html.escape(report.corpus_name)} <small>{html.escape(report.corpus_version)}</small></h1>
<p>{report.passed}/{len(report.cases)} passed · generated {html.escape(report.generated_at)}</p>
<table><thead><tr><th>Case</th><th>Status</th><th>Expected</th><th>Actual</th><th>Transcript</th>
<th>VAD quality</th>
<th>Execution ms</th><th>Failures</th></tr></thead><tbody>{rows}</tbody></table>
<details><summary>Machine-readable report</summary><pre>{data}</pre></details></body></html>
"""


def _format_vad_metrics(metrics: VadQualityMetrics | None) -> str:
    if metrics is None:
        return "unlabeled"
    return html.escape(
        f"coverage={metrics.speech_coverage:.3f}; false_starts={metrics.false_starts}; "
        f"misses={metrics.missed_segments}; false_positive_ms={metrics.false_positive_ms}; "
        f"endpoint_delays_ms={list(metrics.endpoint_delays_ms)}"
    )


def _evaluate_case(
    case: ReplayCase,
    actual_outcome: ReplayOutcome,
    transcript: str,
    speech_segments: int | None,
    *,
    redact_details: bool = False,
) -> tuple[str, ...]:
    failures = []
    if actual_outcome != case.expected.outcome:
        failures.append(f"expected outcome {case.expected.outcome}, got {actual_outcome}")
    for fragment in case.expected.transcript_contains:
        if fragment not in transcript:
            failures.append(
                "final transcript is missing a required private fragment"
                if redact_details
                else f"final transcript does not contain {fragment!r}"
            )
    if case.expected.min_speech_segments:
        if speech_segments is None:
            failures.append("speech segments were required but no segment counter was configured")
        elif speech_segments < case.expected.min_speech_segments:
            failures.append(
                f"expected at least {case.expected.min_speech_segments} speech segments, got {speech_segments}"
            )
    return tuple(failures)


def _default_environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware": platform.machine() or "unspecified",
        "model_set": "unspecified",
        "warmth": "unspecified",
        "concurrency": "1",
    }
