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
separate gates. The current input is an in-memory `ReplayUtterance`; a
manifest-based corpus with provenance, expected outcomes, and report exporters
is still roadmap work.
