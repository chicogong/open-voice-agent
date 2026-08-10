# Architecture

## Objective

Open Voice Agent is a provider-neutral runtime. Its core owns conversation correctness; providers own network/model behavior; transports own bytes and client connections.

```mermaid
flowchart LR
    Client["Client audio and playback acknowledgements"] --> Transport["Transport"]
    Transport --> Audio["Audio normalizer"]
    Audio --> VAD["Adaptive VAD and turn detector"]
    VAD --> ASR["Streaming ASR"]
    ASR --> Round["Round controller"]
    Round --> LLM["Streaming LLM"]
    LLM --> Split["Sentence stream"]
    Split --> TTS["Streaming TTS"]
    TTS --> Buffer["Playback buffer"]
    Buffer --> Transport
    Transport --> Ledger["Playback ledger"]
    Ledger --> History["Confirmed conversation history"]
```

## Ownership

| Component | Owns | Must not own |
|---|---|---|
| `SessionRuntime` | long-lived tasks and session shutdown | current Provider implementation details |
| `RoundController` | lifecycle, terminal states, stale-event rejection | WebSocket or audio buffers |
| `CancellationScope` | work belonging to one round | session-wide transport shutdown |
| `AdaptiveVadPolicy` | thresholds, pre-roll, hysteresis, endpoints | ASR network connection |
| Provider adapter | request/stream/cancel protocol | client WebSocket |
| `PlaybackBuffer` | audio frames, backpressure, fade-out | LLM history |
| `PlaybackLedger` | sent/acknowledged duration and played text | audio synthesis |

## Initial state model

```text
created -> transcribing -> thinking -> speaking -> completed
    |            |            |          |
    +------------+------------+----------+-> interrupted
    +------------+------------+----------+-> failed
```

Terminal rounds cannot resume. Starting another round requires the previous one to be terminal. Late Provider events for a non-active round are rejected and counted.

## Round execution

`SessionRuntime` creates one `CancellationScope` per round. The scope owns the
round task across ASR, LLM, TTS, and transport delivery. Interruption first marks
the round terminal, then closes its playback ledger, then cancels only that
scope. Provider output arriving after that point is counted and rejected before
it reaches the audio sink.

`PlaybackLedger` keeps three separate facts:

1. generated audio came from TTS;
2. sent audio returned successfully from the transport sink;
3. played audio was explicitly acknowledged by the client.

Only the third fact contributes to `played_text`.

## VAD pipeline

`StreamingPcmNormalizer` accepts mono or stereo, little-endian PCM16 streams.
It preserves partial interleaved samples across arbitrary transport chunks,
downmixes before a stateful SoXR conversion, and emits exactly 512 samples of
mono PCM16 at 16kHz per frame. Resampler state belongs to one continuous audio
stream and is reset at a stream boundary, never at a WebSocket chunk boundary.

`SileroVadOnnx` owns recurrent model state and emits one speech probability per
32ms frame. `AdaptiveVadPolicy` owns conversation policy:

- separate start and end thresholds provide hysteresis;
- a rolling start ratio rejects isolated probability spikes;
- an exponential idle noise floor adds an adaptive energy gate;
- pre-roll preserves audio before the confirmed start event;
- minimum speech and trailing silence determine the endpoint.

Model state and policy state reset together between independent streams.

Acoustic VAD answers whether speech is present. It does not decide whether the
speaker has semantically completed a turn. Semantic completion remains a later,
replaceable detector feeding the round controller.

Endpoint behavior is selected through named profiles. The production default
remains `responsive`; historical parameter sets are evaluation-only controls.
They do not silently change runtime behavior.

`historical-dynamic` adds an evaluation-only monotonic energy-promotion
controller. It records strong segments and continuous loud-speech hits, then
changes the next utterance's start ratio. It does not include DRC or injected
noise, because replay showed that preprocessing can remove quiet speech.
