# Architecture

## Objective

Open Voice Agent is a provider-neutral runtime. Its core owns conversation correctness; providers own network/model behavior; transports own bytes and client connections.

## Current implementation boundary

The diagram below is the implemented live ownership model. A connection-scoped
`AgentSession` owns streaming ASR, one identity from speech start through final
playback, LLM/TTS tasks, latency, lifecycle, and interruption.
`BrowserVadSession` owns only normalization, acoustic VAD, and typed speech
actions. `SessionRuntime` keeps its batch-ASR input adapter for compatibility,
then delegates response execution to `AgentSession`. See [API and package
design](api-design.md).

<p align="center">
  <img src="assets/barge-in-sequence.svg" alt="Playout-Truth Barge-in, Smart Turn, and Turn-Scoped Cancellation Architecture" width="100%" />
</p>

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
| `AgentSession` | streaming ASR utterances, response turns, round state, LLM/TTS tasks, playback, latency | WebSocket framing or VAD policy |
| `SessionRuntime` | compatibility batch-ASR input and deterministic session API | duplicate response orchestration or Provider implementation details |
| `AgentSessionReplay` | deterministic canonical-frame input through the live session core | a second round controller or response pipeline |
| `ProviderLifecycleManager` | stage validation, readiness, ownership, reverse close | provider selection or shared-resource policy |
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

`AgentSession` allocates one turn at speech start and keeps that identity through
transcribing, thinking, speaking, and completion. Interruption first marks the
round terminal and playback ledger interrupted, then cancels only the active
response tasks or closes the pending ASR stream. Provider output arriving after
that point is counted and rejected before it reaches the audio sink.

The runtime also creates one `ProviderLifecycleManager`. Provider declarations
are validated during construction. Declared warmup gates the first round, while
shutdown first interrupts the active round and then closes only session-owned
providers in TTS-to-ASR order. Borrowed providers remain application-owned.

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

## Browser input transport

The local diagnostics server serves a same-origin page and WebSocket endpoint.
Each WebSocket owns exactly one `BrowserVadSession`, normalizer, recurrent model
state, and endpoint policy. Its protocol is deliberately small:

1. the browser sends a JSON `hello` with the actual `AudioContext` sample rate,
   channel count, and PCM sample width;
2. the server returns the canonical VAD format in `ready`;
3. AudioWorklet sends bounded binary PCM16 chunks;
4. the server returns throttled `level` telemetry and immediate `vad_event`
   messages;
5. a JSON `stop` flushes the final partial frame and returns `stopped` totals.

When ASR is enabled, acoustic VAD owns utterance boundaries. On
`speech_start`, `BrowserVadSession` emits pre-roll and `AgentSession` creates a
fresh streaming ASR state and round. Live frames become typed speech-frame
actions. Changed hypotheses are emitted as replaceable `transcript` partials.
On `speech_end`, trailing silence is delivered once, `AgentSession` finishes the
stream, and one final transcript advances the same round into LLM/TTS. A
connection stop also finalizes an active utterance before returning totals.

Each WebSocket owns one `AgentSession`. A final transcript advances the numbered
round already created at speech start through the shared `RoundController`.
New `speech_start` cancels the active HTTP stream and invalidates the generation
number, so a late chunk cannot enter the current turn. The TTS path
incrementally extracts completed sentences, runs
Kokoro callback generation on a worker thread, sends PCM16 frames to Web Audio,
and accepts a frame acknowledgement only after browser playback ends. New user
speech invalidates the turn, stops scheduled browser sources, and returns zero
from the next model callback.

The browser path also emits a first-write-wins monotonic turn timeline spanning
VAD end, ASR final, LLM first text and sentence, TTS first PCM, server send,
browser scheduled playback, and playback completion. Browser callbacks are
measured when received by the server and do not claim physical speaker latency.

ASR, LLM, and TTS providers are application-scoped and borrowed by connection
sessions. One shared `ProviderLifecycleManager` validates and warms them during
application startup. Disconnect closes the connection session and its tasks,
but not shared providers; application cleanup closes the manager.

Unexpected origins, invalid control order, unsupported formats, and chunks over
256KiB are rejected. The browser stops rather than silently dropping audio if
its WebSocket send buffer grows beyond 512KiB. The default bind address is
`127.0.0.1`; authentication and TLS are required before exposing this transport
beyond a local diagnostics environment.
