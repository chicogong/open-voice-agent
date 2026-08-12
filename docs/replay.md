# Deterministic Replay

`AgentSessionReplay` feeds canonical 16kHz PCM frames through the same
`AgentSession` used by the browser. It does not implement a separate ASR, round
controller, response pipeline, or playback ledger.

```python
from open_voice_agent import AgentSessionReplay, ReplayUtterance

runner = AgentSessionReplay(session)
result = await runner.run(
    ReplayUtterance(pre_roll=tuple(pre_roll), frames=tuple(speech_frames))
)

assert result.response_text
assert result.playback.sent_frames >= 0
```

The runner preserves one turn identity from speech start through ASR final,
LLM, TTS, and completion. Partial and final transcripts are returned in observed
order. Missing or blank final transcripts raise `ReplayTranscriptError` before
LLM execution.

## What it proves

- deterministic pre-roll and frame ordering;
- streaming ASR partial/final behavior;
- shared round transitions and failure attribution;
- shared LLM/TTS cancellation and playback accounting;
- repeatable unit and future corpus evaluation without WebSocket timing.

## What it does not prove

Replay bypasses microphone capture, network jitter, and physical playback.
Manifest execution does exercise device-rate/channel normalization, but acoustic
VAD segmentation is optional and must be supplied through a segment detector.
Browser E2E and device testing remain separate gates.

## Replay manifest v1

`load_replay_manifest()` validates a portable JSON manifest before any audio is
executed. Every case requires a relative path, SHA-256, license, source,
language, data classification, redistribution decision, scenario tags, and an
expected outcome. `verify_replay_audio()` prevents silent fixture drift and
rejects paths outside the corpus directory.

```json
{
  "schema_version": 1,
  "corpus": {
    "name": "public-controls",
    "version": "2026.08",
    "license": "CC0-1.0",
    "source": "project-generated deterministic controls"
  },
  "cases": [{
    "id": "clean-short-zh",
    "audio": {
      "path": "audio/clean-short-zh.wav",
      "sha256": "64-lowercase-hex-characters",
      "license": "CC0-1.0",
      "source": "synthetic control generated for this corpus",
      "classification": "synthetic",
      "redistribution_allowed": true,
      "language": "zh-CN"
    },
    "tags": ["clean", "short"],
    "expected": {
      "outcome": "completed",
      "transcript_contains": ["你好"],
      "min_speech_segments": 1,
      "speech_intervals_ms": [
        {"start_ms": 240, "end_ms": 1640}
      ]
    }
  }]
}
```

`speech_intervals_ms` is optional so older v1 manifests remain valid. When it is
present, it is the human-reviewed truth for VAD quality. Intervals are half-open,
sorted, non-overlapping source-audio millisecond ranges. An empty array means a
labeled negative control with no speech; a missing field means the case has not
been labeled and must not contribute to aggregate VAD quality metrics.

Private audio may be referenced locally with `classification: "private"` and
`redistribution_allowed: false`; it must not be committed or included in
generated artifacts. Reports redact private transcripts, responses, and error
details by default. `include_private_text=True` is an explicit local-only opt-in;
do not use it for CI or share the resulting artifacts.

Verify the schema, provenance, paths, and every audio checksum without loading
models:

```bash
uv run ova replay check path/to/manifest.json
```

## Executing a corpus

`ManifestReplayRunner` verifies each WAV, streams it through the existing PCM
normalizer, creates a fresh `AgentSession` per case, and uses
`AgentSessionReplay`. The session factory is application-owned so the runner
does not choose ASR, LLM, or TTS providers.

```python
from pathlib import Path

from open_voice_agent import load_replay_manifest
from open_voice_agent.evaluation.replay_runner import (
    ManifestReplayRunner,
    replay_report_html,
    replay_report_json,
    replay_report_junit,
)
from open_voice_agent.vad import detect_frames

manifest_path = Path("corpus/manifest.json")
manifest = load_replay_manifest(manifest_path)
report = await ManifestReplayRunner(
    manifest_path,
    manifest,
    session_factory=create_session_for_case,
    vad_segment_detector=lambda frames: detect_frames(frames, vad_processor),
    environment={"model_set": "local-v1", "warmth": "warm"},
).run()

Path("report.json").write_text(replay_report_json(report), encoding="utf-8")
Path("report.xml").write_text(replay_report_junit(report), encoding="utf-8")
Path("report.html").write_text(replay_report_html(report), encoding="utf-8")
```

The JSON report is intended for further analysis, JUnit for CI, and the HTML is
self-contained for local review. Reports include corpus identity, environment,
per-case outcome, transcript, response, frame/audio counts, execution duration,
errors, and expectation failures. Labeled cases additionally report speech
coverage, false-positive milliseconds, false starts, missed reference segments,
signed onset delay, and signed endpoint delay. The suite summary reports
coverage weighted by reference speech duration and nearest-rank onset/endpoint
P50/P95/P99. Negative onset means pre-roll before reference speech; negative
endpoint delay means the detector ended before the reference boundary.
Stage latency percentiles remain a separate roadmap item.

The detector callback must return non-overlapping `VadSegment` values in source
audio time. `detect_frames()` resets the supplied processor before and after a
case, so one model/policy pair can be reused sequentially without carrying VAD
state across cases. Corpus labels still require human review; model probability
thresholds are not acceptable ground truth.
