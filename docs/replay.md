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
VAD segmentation is optional and must be supplied through a segment counter.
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
      "min_speech_segments": 1
    }
  }]
}
```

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

manifest_path = Path("corpus/manifest.json")
manifest = load_replay_manifest(manifest_path)
report = await ManifestReplayRunner(
    manifest_path,
    manifest,
    session_factory=create_session_for_case,
    segment_counter=count_speech_segments,
    environment={"model_set": "local-v1", "warmth": "warm"},
).run()

Path("report.json").write_text(replay_report_json(report), encoding="utf-8")
Path("report.xml").write_text(replay_report_junit(report), encoding="utf-8")
Path("report.html").write_text(replay_report_html(report), encoding="utf-8")
```

The JSON report is intended for further analysis, JUnit for CI, and the HTML is
self-contained for local review. Reports include corpus identity, environment,
per-case outcome, transcript, response, frame/audio counts, execution duration,
errors, and expectation failures. They do not yet provide VAD false-start/miss
metrics or latency percentiles.
