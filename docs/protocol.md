# Browser WebSocket protocol

## Status and scope

The local diagnostics endpoint is `GET /ws/vad`. Browser protocol v1 implements
explicit handshake version negotiation and typed inbound control parsing. It
remains experimental: most server event payloads are still constructed as
dictionaries and compatibility is not frozen.

The transport is loopback-only by default and has no authentication or TLS.

## Connection lifecycle

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as Local server
    B->>S: hello JSON
    S-->>B: ready JSON
    loop microphone active
        B->>S: binary PCM16 chunk
        S-->>B: level / vad_event / transcript
        S-->>B: assistant / audio_frame / latency
        B->>S: playback_started / playback_ack
    end
    B->>S: stop JSON
    S-->>B: stopped JSON
    S--xB: close 1000
```

The first client message must be `hello`. Afterwards, only bounded binary audio,
`playback_started`, `playback_ack`, and `stop` are accepted.

## Client messages

### `hello`

```json
{"type":"hello","protocol_version":1,"sample_rate":48000,"channels":1,"sample_width":2}
```

- `sample_width` must be `2` (little-endian PCM16).
- Mono and stereo input are supported.
- The declared format is immutable for the connection.
- Unsupported or missing versions return `unsupported_protocol_version`, the
  server's `supported_versions`, and close code `1003`.

### Binary audio

Each binary WebSocket message contains interleaved PCM16 in the declared input
format. A message larger than 256 KiB is rejected. Chunk boundaries do not reset
the resampler, recurrent VAD, or ASR stream.

### Playback controls

```json
{"type":"playback_started","turn_id":1,"frame_id":"frame-1"}
{"type":"playback_ack","turn_id":1,"frame_id":"frame-1"}
```

`playback_started` reports that Web Audio reached the source's scheduled start
callback. `playback_ack` is sent after that source fires `ended`. Neither event
proves physical sound reached a human listener.

### `stop`

```json
{"type":"stop"}
```

The server flushes input state, finalizes an active ASR utterance once, emits
`stopped`, and closes normally.

## Server messages

| Type | Purpose | Important fields |
| --- | --- | --- |
| `ready` | accepted version, input, and enabled stages | `protocol_version`, `input`, `vad`, `asr`, `llm`, `tts` |
| `level` | throttled signal telemetry | probability, peak, energy, VAD state |
| `vad_event` | immediate speech boundary | event, audio-relative `at_ms`, probability |
| `transcript` | replaceable partial or immutable final | utterance ID, text, `is_final` |
| `assistant` | streamed answer text | turn ID, delta, full text, `is_final` |
| `assistant_cancelled` | barge-in invalidated a turn | turn ID and reason |
| `audio_frame` | base64 PCM16 for Web Audio | identity, format, duration, payload |
| `playback_state` | generated/sent/played ledger | durations, frame counts, played text |
| `latency` | cumulative first-observed timeline | milestones, durations, interrupted flag |
| `error` | protocol or provider failure | message and optional stage |
| `stopped` | final input totals | frames, audio duration, peak probability |

`latency.milestones_ms` is relative to the turn's server-observed speech start.
`latency.durations_ms` contains only durations whose start and end milestones
have both occurred.

## Ordering and interruption rules

1. A final transcript with non-empty text starts one assistant turn.
2. A new `speech_start` invalidates the active assistant turn before its VAD
   event is delivered to the client.
3. Output carrying a stale turn identity must not be sent.
4. Playback frame identity is validated before accepting browser callbacks.
5. Latency milestones are first-write-wins.
6. Generated, sent, and played audio remain separate counters.

## Errors and close behavior

- Invalid JSON, control order, type, or playback identity: a versioned `error`
  with a machine-readable `code`, then close `1003`.
- Invalid or oversized audio: versioned `invalid_audio_chunk`, then close `1009`.
- Cross-origin WebSocket upgrade: HTTP `403`.
- Client disconnect: the active LLM/TTS task is cancelled and session state is discarded.

## Versioning status and next work

Protocol v1 now has:

- `protocol_version` in `hello`, `ready`, and `/health` discovery;
- a server-supported version list and explicit incompatibility error;
- typed dataclasses for `hello`, `stop`, `playback_started`, and `playback_ack`;
- golden unit fixtures and a WebSocket incompatibility test.

Before declaring v1 stable:

- define typed server-event payloads from one schema source;
- add golden fixtures for every outbound message;
- define additive versus incompatible field rules;
- add a compatibility test that runs an older supported client fixture;
- define binary envelopes before supporting multiple audio encodings.

Until compatibility is frozen, the browser UI shipped in the same wheel is the
only supported client and must be upgraded with the server.
