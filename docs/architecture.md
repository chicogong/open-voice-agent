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
