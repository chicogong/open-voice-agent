# API and package design

## Status

This document defines the canonical public surfaces of Open Voice Agent and the
architectural boundaries that govern them. Legacy pre-alpha shims
(`StreamingTurnCoordinator`, `SessionEmitter`) have been removed.

## Canonical public surfaces

| Surface | Status | Intended use |
| --- | --- | --- |
| `ova ...` | recommended | local diagnostics, browser server, model acquisition, validation, and `ova bench` |
| `VoiceAgent` | experimental high-level | 10-line local/cloud facade (`VoiceAgent.mock()`, `VoiceAgent.from_env()`, `ask()`, `evaluate_turn()`, `serve_browser()`) |
| `AgentSession` | experimental core | transport-neutral streaming ASR/LLM/TTS turns, cancellation, playout-reconciled history, playback, latency, and lifecycle |
| `AgentSessionConfig`, `TurnPolicy`, `AgentProviders` | experimental construction | immutable session identity/turn behavior and a typed bundle of replaceable stage adapters |
| `TurnDecisionEngine`, `LocalRuleTurnEngine`, `TurnPilotBridgeAdapter` | experimental turn-taking | semantic turn completion, backchannel ignore, echo suppression, and deliberate barge-in gating |
| `SessionEvent` and concrete event dataclasses | experimental event API | immutable lifecycle, turn state, assistant text, playback, cancellation, policy, turn-decision, latency, and provider-error facts |
| `BrowserServerConfig`, `create_browser_app`, `run_browser_server` | experimental transport | declarative typed browser server configuration and aiohttp/WebSocket assembly |
| `OpenAICompatibleLlm`, `OllamaStreamingLlm` | experimental LLM | zero-core-dependency SSE streaming LLM adapters (OpenAI/DeepSeek/Qwen/Groq/vLLM and local Ollama) |
| `AsyncStreamingAsr`, `ThreadedAsyncAsrAdapter` | experimental ASR | non-blocking streaming ASR contract and thread-pool bridge for synchronous recognizers |
| `StreamingInputTTSProvider`, `RealtimeSpeechProvider` | experimental speech | dual-stream TTS (text-stream in, audio-stream out) and native Speech-to-Speech protocol boundary |
| `AgentSessionReplay`, `ManifestReplayRunner`, `SessionScenarioRunner` | experimental evaluation | deterministic replay, labeled VAD corpus benchmarks, and multi-turn barge-in/fault benchmarks (`ova bench`) |
| `SessionRuntime` | compatibility core | batch-ASR input adapter delegating post-transcript execution to `AgentSession` |
| `AdaptiveVadPolicy`, `VadProcessor` | experimental | acoustic endpoint policy and replay evaluation |

## Architectural boundaries

### 1. One live orchestration core (`AgentSession`)

`AgentSession` owns streaming ASR, LLM/TTS tasks, `RoundController`,
interruption, playout-reconciled interrupted history, `TurnDecisionEngine`
gating, playback accounting, latency timelines, and provider lifecycle.
`VoiceAgent`, `create_browser_app`, `AgentSessionReplay`, `SessionScenarioRunner`,
and `SessionRuntime` all delegate turn execution to `AgentSession`.

### 2. Zero-core-dependency base package

`open-voice-agent` keeps `dependencies = []` in `pyproject.toml`. Importing
`open_voice_agent`, `open_voice_agent.cli`, `open_voice_agent.llm`, or
`open_voice_agent.transport.config` never imports `numpy`, `onnxruntime`,
`sherpa_onnx`, or `aiohttp`. `open_voice_agent.transport` exports
`BrowserServerConfig` eagerly and lazy-loads `browser.py` via PEP 562
`__getattr__` only when the browser server is started.

### 3. Typed outbound browser protocol boundary

Browser protocol v1 negotiates its version, parses inbound handshake and control
messages into typed dataclasses, and serializes server message types (including
`TurnDecisionMessage`) from immutable models. Transport-neutral session events
are validated at the browser edge. See [Protocol](protocol.md).

### 4. Typed single-consumer `SessionEventSink`

`SessionEventSink` is one callback owned by one `AgentSession`; it is not a
publish/subscribe bus. The sink accepts the public `SessionEvent` union:

| Event | Core meaning |
| --- | --- |
| `SessionLifecycleEvent` | logical session became ready or closed |
| `TurnStateEvent` | turn entered created, transcribing, thinking, speaking, completed, interrupted, or failed |
| `AssistantTextEvent` | cumulative and delta assistant text for one turn |
| `PlaybackStateEvent` | generated, sent, and acknowledged-played audio facts |
| `TurnCancelledEvent` | turn was invalidated with an explicit reason |
| `TurnPolicyRejectedEvent` | session policy rejected speech interruption or programmatic replacement |
| `TurnDecisionEvent` | `TurnDecisionEngine` action (`interrupt`, `backchannel`, `ignore_echo`, `hold`, `commit`, `none`) with reason and engine name |
| `TurnLatencyEvent` | immutable relative milestones and derived durations |
| `SessionErrorEvent` | asynchronous provider stage failed for an identified turn |

Every event carries a monotonic `timestamp_ns` and a session-wide `sequence`
starting at 1. One worker invokes the sink in FIFO order; sink latency or
callback exceptions never block or masquerade as provider failures. Privacy
defaults strip user transcripts, hide `played_text` unless
`SessionEventPrivacy.include_played_text` is enabled, and redact raw provider
errors unless `include_provider_error_message` is enabled.

### 5. Declarative configuration and construction

Two clean construction paths serve different callers:

**High-level facade (`VoiceAgent`)**:

```python
from open_voice_agent import VoiceAgent

async with VoiceAgent.from_env() as agent:
    reply = await agent.ask("Hello, how are you?")
    print(reply.assistant_text)
```

**Explicit runtime composition (`AgentSession.from_config`)**:

```python
from open_voice_agent import (
    AgentProviders,
    AgentSession,
    AgentSessionConfig,
    LocalRuleTurnEngine,
    TurnPolicy,
)

config = AgentSessionConfig(
    session_id="support-call-42",
    turn_policy=TurnPolicy(
        allow_speech_interruptions=True,
        allow_turn_replacement=True,
        record_interrupted_played_history=True,
        tts_sentence_max_chars=80,
    ),
)
session = AgentSession.from_config(
    config,
    AgentProviders(asr=stt, llm=llm, tts=tts, turn_engine=LocalRuleTurnEngine()),
    emit=emit_event,
    emit_audio=emit_audio,
)
```

**Declarative browser server (`BrowserServerConfig`)**:

```python
from open_voice_agent.transport import BrowserServerConfig, run_browser_server

run_browser_server(
    BrowserServerConfig(
        host="127.0.0.1",
        port=8765,
        enable_asr=True,
        enable_llm=True,
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        enable_tts=True,
        smart_turn=True,
    )
)
```

See [`examples/custom_llm.py`](../examples/custom_llm.py) for a complete
third-party LLM adapter using only public imports.

## Public API rules

1. Every public symbol is exported from one documented package entrypoint.
2. Public inputs and outputs are strictly typed; `dict[str, Any]` stays at wire edges.
3. Async resources expose explicit `warmup()` and `aclose()` behavior via `ProviderLifecycleManager`.
4. Cancellation behavior is part of the contract and verified by timeout and task-leak tests.
5. Provider-specific configuration never enters `AgentSessionConfig`.
6. Events use public immutable dataclasses, monotonic timestamps, and FIFO session sequencing.
7. API changes update English and Chinese usage docs in the same commit.
