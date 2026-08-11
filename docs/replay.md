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

Replay bypasses microphone capture, device-rate normalization, acoustic VAD,
network jitter, and physical playback. Browser E2E and device testing remain
separate gates. Runtime input remains an in-memory `ReplayUtterance`; the
manifest below defines corpus identity and evidence but does not yet convert WAV
files into frames or generate aggregate reports.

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
generated artifacts. The next evaluation step is WAV-to-frame execution plus
JSON/JUnit/HTML aggregate reports.
