# Streaming Telemetry (`TextIdx`) and Relay Boundary

## 1. Per-Sentence `TextIdx` Tracking and Four-Stage Timing

Every turn in `open-voice-agent` assigns a 0-based `text_idx` to each clause produced by `SentenceChunker` so that text deltas, text normalization, synthesis, and playback events remain aligned even while multiple sentences are in flight simultaneously.

JSONL telemetry (`~/.open-voice-agent/logs/latest.jsonl`) and the admin snapshot (`/api/logs/latest`) track four critical-path milestones relative to turn origin (`t_origin`):

1. `first_sentence_ms`: time until `text_idx=0` is segmented by `SentenceChunker` (`sentence_ready` event).
2. `tn_first_ms`: time until `text_idx=0` completes speech cleaning / normalization (`sentence_ready` event).
3. `first_audio_ms`: time until the first non-empty PCM16LE chunk is emitted by the TTS backend (`tts_first_chunk` and WS `latency` event).
4. `playback_start_ms`: time until the client/relay confirms audio playback has started, delivered asynchronously via the `playback_start` WebSocket message without blocking subsequent audio frames.

## 2. Guarding Against Silent Sentence Drops (`EOF 200` Blind Spot)

A streaming TTS session can finish cleanly even when an upstream backend rejects an individual sentence or produces zero audio frames. Treating session completion alone as success hides two failure modes:

- **Partial sentence drop**: e.g. sentences `0` and `2` succeed while sentence `1` fails (`sentence-failed`). `VoiceSession` records `sentence_failed` per failed `text_idx`, increments `failed_sentence_count`, emits a `warning` (`code="sentence_failed"`), and marks `round_summary.status = "degraded"`.
- **Zero-audio round**: e.g. the only sentence (or all sentences) fails and `sent_first == False` while `sentence_count > 0`. `VoiceSession` records `zero_audio_round`, increments `zero_audio_round_count`, emits a `warning` (`code="zero_audio_round"`), and marks `round_summary.status = "error"` (`zero_audio: true`) rather than `"ok"`.

## 3. Orchestration vs. Relay Boundary (`open-voice-agent` vs. `stream-relay-go`)

Responsibilities are partitioned by state lifetime:

| Layer | Owns | Does NOT Own |
| --- | --- | --- |
| `open-voice-agent` (Session Orchestrator) | Turn lifecycle, `SentenceChunker`, `TextIdx` numbering, resume/skip filtering, speech cleaning, TTS backend adapters, cancellation, and `TaskId`/`RoundId`/`TextIdx` JSONL telemetry. | Low-level transport codec transcoding or multi-hop edge fanout. |
| `stream-relay-go` (Audio Relay) | Connection multiplexing, protocol/codec forwarding, backpressure buffering on the wire, and asynchronous `playback_start` / delivery-cost feedback back to the session over the same connection. | Sentence splitting, Markdown/text cleaning, or per-sentence retry/orchestration rules. |

Keeping sentence state inside `open-voice-agent` ensures that chunking, cleaning, or resume rule updates never require coordinated changes in the Go relay layer.
