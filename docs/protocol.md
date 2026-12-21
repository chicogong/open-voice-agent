# Browser WebSocket protocol

## Status and scope

The local diagnostics endpoint is `GET /ws/vad`. Browser protocol v1 implements
explicit handshake version negotiation, typed inbound controls, and immutable
typed models for every server message. The WebSocket edge serializes only these
models; its one `SessionEventSink` maps public typed events into protocol
messages. The adapter explicitly opts in to played text and raw Provider error
messages to preserve the existing direct user-facing v1 shape; this is not the
core privacy default.
Session lifecycle, internal turn-state, and policy-rejection events do not leak
onto the wire. Protocol v1 is
still experimental while the compatibility policy is exercised in releases.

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
`set_persona`, `playback_started`, `playback_ack`, and `stop` are accepted.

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

### Persona selection

`GET /api/personas` lists the available IDs and the default ID. System prompts
stay on the server. The optional `persona` field in `hello` selects an initial
role. Omitting it preserves the configured provider settings.

After the handshake, change the role without reconnecting.

```json
{"type":"set_persona","persona":"coach"}
```

The server replies with `persona_updated` and a public `persona` object.
The selected prompt, voice and speed apply to this connection only, where
supported by the provider. Changing roles clears the session's conversation
history. Use one of the IDs returned by the server.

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
| `turn_decision` | Smart Turn gating outcome | action, reason, engine, `decided_at_ms`, `is_current`, turn ID |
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
7. `assistant_cancelled` is derived from `TurnCancelledEvent`; the transport
   does not independently infer cancellation from a method return value.

## Protocol v1 compatibility rules

- Existing message types, required fields, field meanings, and JSON value types
  cannot be removed or changed within v1.
- New optional fields are additive. A v1 client must ignore fields it does not
  understand.
- A new message type is additive only when an older client can safely ignore it;
  otherwise it requires a new protocol version.
- New required client fields, renamed fields, changed units, changed binary
  encoding, or changed ordering guarantees require a new protocol version.
- `ready.protocol_version` is authoritative for the connection. A mismatch
  closes before audio is accepted.
- The checked-in server-message golden fixture records the complete current v1
  encoding; changes require an explicit compatibility review.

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
- typed models for all 11 outbound message types;
- a checked-in golden JSON fixture, runtime-to-wire validation tests, and a
  WebSocket incompatibility test;
- explicit additive and incompatible change rules.

Before declaring v1 stable:

- run the frozen v1 fixture against an independently versioned older client;
- define binary envelopes before supporting multiple audio encodings.

Until compatibility is frozen, the browser UI shipped in the same wheel is the
only supported client and must be upgraded with the server.
