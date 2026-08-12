# API and package design

## Status

This document separates the API that exists today from the target public API.
Nothing in the target sections is a compatibility promise until it is exported
from `open_voice_agent` and covered by contract tests.

## Current callable surfaces

| Surface | Status | Intended use |
| --- | --- | --- |
| `ova ...` | recommended | local diagnostics, model acquisition, validation, and demos |
| `create_browser_app(...)` | experimental | assemble the current browser pipeline with replacement providers |
| `AgentSession` | experimental core | transport-neutral streaming ASR/LLM/TTS turns, cancellation, playback, latency, and lifecycle |
| `AgentSessionConfig`, `TurnPolicy`, `AgentProviders` | experimental construction | immutable session identity/turn behavior and a typed bundle of replaceable stage adapters |
| `SessionEvent` and concrete event dataclasses | experimental event API | immutable session lifecycle, turn state, assistant text, playback, cancellation, policy, latency, and provider-error facts |
| `AgentSessionReplay` | experimental | deterministic canonical-frame replay through `AgentSession` |
| `ManifestReplayRunner` | experimental evaluation | verified WAV corpus execution and JSON/JUnit/HTML reports |
| `evaluation.vad_corpus.VadCorpusRunner` | experimental evaluation | labeled, standalone VAD benchmark without Agent providers |
| `SessionRuntime` | compatibility core | batch-ASR input followed by the shared `AgentSession` response core |
| `StreamingTurnCoordinator` | compatibility | deprecated import wrapper around `AgentSession` |
| `AdaptiveVadPolicy`, `VadProcessor` | experimental | acoustic endpoint policy and replay evaluation |
| Provider protocols and capabilities | experimental | typed stage, streaming, cancellation, warmup, async-close, metrics, language, and sample-rate facts |

The project must not call these APIs stable merely because they are importable.

## Audit findings

### Resolved: one live orchestration core

`AgentSession` owns streaming ASR, LLM/TTS tasks, `RoundController`,
interruption, playback, latency, and provider lifecycle. Browser VAD emits typed
actions into this facade. `AgentSessionReplay` feeds canonical frames into the
same API, and `SessionRuntime` delegates post-transcript response execution to
it. The remaining split is an intentional compatibility input adapter for
batch ASR, not a second response orchestrator.

### P1: batch ASR compatibility boundary

`runtime.providers.ASRProvider` accepts a complete `bytes` utterance for the
legacy deterministic API, while the live session uses
`StreamingAsr.accept(PcmFrame)` and `finish()`.

Target: make the distinction explicit:

```python
class StreamingSTT(Protocol):
    def push(self, frame: PcmFrame) -> TranscriptUpdate | None: ...
    def finish(self) -> TranscriptUpdate | None: ...
    async def aclose(self) -> None: ...


class STTProvider(Protocol):
    capabilities: STTCapabilities
    def create_stream(self, config: STTStreamConfig) -> StreamingSTT: ...
```

Batch transcription can remain a separate optional protocol. It should not be
named as if it represents the streaming runtime.

### Resolved: typed outbound protocol boundary

Browser protocol v1 negotiates its version, parses inbound handshake and control
messages into typed dataclasses, and serializes all 11 server message types from
immutable models. Transport-neutral session events are validated at the browser
edge. A checked-in golden JSON fixture and explicit additive/incompatible rules
lock the current v1 shape. See [Protocol](protocol.md).

### Resolved: typed single-consumer session event sink

`SessionEventSink` is one callback owned by one `AgentSession`; it is not a
publish/subscribe bus. The compatibility name `SessionEmitter` remains an
internal pre-alpha alias. The sink accepts the public `SessionEvent` union
instead of `dict[str, object]`. Its concrete immutable types are:

| Event | Core meaning |
| --- | --- |
| `SessionLifecycleEvent` | the logical session became ready or closed |
| `TurnStateEvent` | one identified turn entered created, transcribing, thinking, speaking, completed, interrupted, or failed |
| `AssistantTextEvent` | cumulative and delta assistant text for one turn |
| `PlaybackStateEvent` | generated, sent, and acknowledged-played audio facts |
| `TurnCancelledEvent` | one turn was invalidated with an explicit reason |
| `TurnPolicyRejectedEvent` | session policy rejected speech interruption or programmatic replacement |
| `TurnLatencyEvent` | immutable relative milestones and derived durations |
| `SessionErrorEvent` | an asynchronous provider stage failed for an identified turn |

Every event carries a monotonic `timestamp_ns` and a Session-wide `sequence`.
The first queued event is 1 and every later event increments by one, including
across turns. One worker invokes the sink in FIFO sequence order. Event
producers only enqueue: sink latency and callback exceptions cannot delay or be
classified as ASR, LLM, or TTS failure. `wait_event_sink_idle()` is the explicit
observation/testing barrier. Callback exceptions are available as
`SessionEventSinkFailure` records and are never sent recursively to the sink.

The queue is intentionally Session-local and single-consumer. Fan-out,
subscription, replay, persistence, delivery retries, and cross-session ordering
are out of scope; callers that need them must implement them behind their one
sink callback. Producers use an in-memory non-blocking queue, so a permanently
slow sink can accumulate a Session-local backlog; `wait_event_sink_idle()` and
`close()` may wait for that sink even though Provider execution does not.

Privacy defaults are enforced before delivery:

- user transcripts are not `SessionEvent` payloads;
- `PlaybackStateEvent.played_text` is empty unless
  `SessionEventPrivacy.include_played_text` is true;
- `SessionErrorEvent.message` is `provider operation failed` unless
  `include_provider_error_message` is true.

Assistant response text remains part of `AssistantTextEvent` by contract and
must be treated as sensitive by sink implementations. The Browser v1 adapter
explicitly opts in to played text and raw Provider messages because those
values were already part of its direct user-facing protocol. Provider stages
use `ProviderStage`, not transport strings. JSON `type`, protocol version,
base64 audio, close codes, and other wire concerns remain outside runtime types.

Browser protocol v1 maps assistant text, playback, cancellation, latency, and
provider errors to its existing messages. Lifecycle, turn-state, and policy
events have no v1 wire representation and are intentionally ignored at that
adapter boundary. The checked-in golden fixture proves the wire shape did not
change.

### P1: provider lifecycle orchestration

Typed immutable capabilities now describe stage, streaming direction,
cancellation, warmup, metrics, language, and sample rates. Optional
`WarmableProvider` and `AsyncCloseableProvider` protocols are also defined.
`ProviderLifecycleManager` validates declarations, tracks readiness, and closes
owned resources in reverse order while aggregating failures. `SessionRuntime`
uses a session-local manager. Browser application startup shares one manager
across connection-scoped `AgentSession` instances, so provider warmup happens
once and a disconnect cannot close shared providers. Streaming ASR is included
in that application lifecycle, while each recognizer stream remains scoped to
one utterance.

The remaining target behavior is:

```python
class Provider(Protocol):
    capabilities: ProviderCapabilities
    async def warmup(self) -> None: ...
    async def aclose(self) -> None: ...
```

The unified session reuses this manager. It must still expose typed lifecycle
failure events and make per-turn stream cleanup explicit. Capabilities remain
data, not assumptions inferred from a concrete class name. See [Provider
contracts](providers.md).

### P2: package ownership

`StreamingTurnCoordinator` is now only a compatibility wrapper around
`runtime.AgentSession`; cross-stage coordination no longer lives under `llm/`.
`transport/browser.py` still owns VAD action routing, session assembly,
protocol, and security responsibilities and remains too broad.

Target structure:

```text
open_voice_agent/
├── session/          # AgentSession, Turn, policy, cancellation
├── protocol/         # typed events and versioned wire messages
├── metrics/          # stage metrics, timelines, exporters
├── providers/        # protocols and capabilities only
├── plugins/
│   ├── silero/
│   ├── sherpa_asr/
│   ├── ollama/
│   └── kokoro/
├── transports/
│   ├── websocket/
│   └── replay/
└── cli/
```

This migration should be incremental. Compatibility imports remain until one
documented minor release removes them.

### Partly resolved: configuration and construction

`AgentSessionConfig`, `TurnPolicy`, and `AgentProviders` are immutable public
types. `AgentSession.from_config(...)` is now the preferred construction path,
and browser connections use it internally. Session policy owns speech
interruption, programmatic turn replacement, and LLM-to-TTS sentence sizing;
acoustic VAD thresholds remain in the VAD package.
When speech interruption is disabled, `start_utterance()` leaves the active
assistant turn untouched and returns `blocked_by_policy=True`; the transport can
decide how to represent that policy outcome to its client.

[`examples/custom_llm.py`](../examples/custom_llm.py) implements a complete
third-party LLM adapter using documented imports only. CI lints, strictly type
checks, and executes the example.

```python
config = AgentSessionConfig(
    session_id="support-call-42",
    turn_policy=TurnPolicy(
        allow_speech_interruptions=True,
        allow_turn_replacement=True,
        tts_sentence_max_chars=80,
    ),
)
session = AgentSession.from_config(
    config,
    AgentProviders(asr=stt, llm=llm, tts=tts),
    emit=emit_event,
    emit_audio=emit_audio,
)
```

Remaining: add typed configuration owned by each concrete adapter, replace the
browser server's primitive assembly arguments with a browser config/factory,
and keep model download semantics outside transport construction.

## Public API rules

1. A public symbol is exported from one documented package entrypoint.
2. Public inputs and outputs are typed; `dict[str, Any]` stays at wire edges.
3. Async resources expose explicit warmup and close behavior.
4. Cancellation behavior is part of the contract and has a timeout test.
5. Provider-specific configuration never enters the core session model.
6. Events use public immutable types, monotonic timestamps, session/turn identity, and
   a documented ordering rule.
7. API changes update English and Chinese usage docs in the same commit.

## Migration sequence

1. [done] Complete typed outbound wire messages and define protocol v1 compatibility rules.
2. [done] Define streaming STT, LLM, TTS, sink, and provider capability contracts.
3. [done] Move streaming ASR ownership into transport-independent `AgentSession`.
4. [done] Adapt deterministic replay and batch response execution to the same session core.
5. [done] Move session construction to immutable config and typed provider bundles.
6. [done] Replace loose session/latency payloads with a typed event union and browser adapter.
7. Split browser protocol/server/security assembly and remove the coordinator compatibility wrapper.
8. Freeze a `0.x` compatibility policy and publish generated API reference.

## Acceptance criteria for the stable facade

- the deterministic demo and real browser use the same turn controller;
- a provider matrix proves swap, warmup, cancellation, close, and failure;
- no provider class is imported by core session modules;
- browser reconnect creates a clean session with no leaked model stream state;
- latency and playback events use the same typed single-consumer sink;
- mypy verifies a third-party example adapter without importing internals.
