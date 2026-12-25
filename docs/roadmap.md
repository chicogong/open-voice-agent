# Roadmap

**Build 10** · [默认后台语音、语速、唤醒与测试边界](assistant-build10.md)。下文的旧版语音默认值仅作历史记录。

**Build 9** · [单框交互、语音指令与本机诊断](assistant-build9.md)。历史版本截图和操作说明见下文。

**Build 8 desktop update.** [Assistant-first product direction and acceptance](assistant-build8.md) · [Nine upstream implementations and reuse decisions](assistant-research.md). Earlier entries retain their original scope.

This is the canonical feature backlog for Open Voice Agent. It is ordered by
correctness, measurability, and developer ergonomics — not raw provider count.
Checked items exist on the current development branch; unchecked items are
plans, not product claims.

## Product track · current priority

[Desktop strategy and release gates](desktop-strategy.md) defines v0.4 Guide → v0.5 Assist → v0.6 Continuous → v1. Build 4 adds an opt-in [reviewed automation preview](desktop-guide.md) alongside Guide. Up to three windows and 12 steps are covered by the local executor. See [real application trials](desktop-validation.md) for limits. Keep M2/M3 as release gates. Next validate more applications and devices, improve ambiguous control handling and require a new review for any proposed recovery after an interruption.

## Runtime milestones

| Order | Milestone | Status | Outcome |
| --- | --- | --- | --- |
| M0 | Executable local cascade | complete | one interruptible browser path with real local adapters and layered tests |
| M1 | Stable session surface | complete (core) | `VoiceAgent` facade, `AgentSessionConfig`, `BrowserServerConfig`, zero-legacy cleanup, typed event sink |
| M2 | Reproducible quality baseline | active | `ova bench` multi-turn/barge-in/fault harness, replay manifests, held-out real-device corpus |
| M3 | Natural turn taking | active | `TurnDecisionEngine` (default-on), backchannel/echo gating, playout-confirmed history reconciliation |
| M4 | Provider and transport ecosystem | next | `OpenAICompatibleLlm` (done), `RealtimeSpeechProvider` contract (done), WebRTC transport, second STT/TTS |
| M5 | Agentic voice | deferred | tools and MCP with cancellation, confirmation, privacy, and handoff semantics |

Work may proceed in parallel only when it does not weaken an earlier milestone's
invariants: turn correctness, cancellation, playback truth, and reproducible
evidence always outrank adding integrations.

## M0 — executable local cascade

Status: complete.

- [x] typed round lifecycle and terminal states;
- [x] turn-scoped cancellation and stale-event rejection;
- [x] generated, sent, and browser-acknowledged audio ledger;
- [x] canonical PCM16 frames and stateful 48kHz-to-16kHz normalization;
- [x] pinned Silero VAD with adaptive acoustic endpoint policy and pre-roll;
- [x] local browser microphone, low-latency 1024-sample AudioWorklet, WebSocket, and diagnostics UI;
- [x] streaming X-ASR, Ollama/Qwen3, and Kokoro adapters;
- [x] browser barge-in cancellation and playback acknowledgements;
- [x] monotonic turn timeline through browser playback completion;
- [x] browser protocol v1 negotiation and typed inbound/outbound messages (including `turn_decision`);
- [x] typed provider capabilities, warmup, ownership, and reverse close;
- [x] one transport-neutral `AgentSession` for live, response, replay, and benchmark work;
- [x] deterministic, real-model, and Chromium evidence layers;
- [x] read-only GitHub CI for lint, typing, coverage, build, isolated import, and Python 3.10–3.13;
- [x] fixed read-only `ova doctor` preflight, `ova start` local profile, and 60s `ova quickstart --golden-run`.

## M1 — stable session surface

Status: core complete; remaining structural splits are tracked for `0.2.0`.

- [x] immutable `AgentSessionConfig`, `TurnPolicy`, and typed `AgentProviders`;
- [x] declarative `BrowserServerConfig` replacing 17-argument server assembly, with lazy `transport/__init__.py` keeping base package zero-dependency;
- [x] high-level 10-line `VoiceAgent` facade (`VoiceAgent.mock()`, `VoiceAgent.from_env()`, `ask()`, `evaluate_turn()`, `serve_browser()`);
- [x] typed, isolated single-consumer `SessionEventSink` (`SessionEvent` union);
- [x] remove deprecated pre-alpha shims (`StreamingTurnCoordinator`, `SessionEmitter`);
- [x] public third-party adapter example (`examples/custom_llm.py`) verified by lint, mypy, and tests;
- [ ] split `transport/browser.py` into focused route/protocol/security modules;
- [ ] split `cli.py` argument parsing from command handlers;
- [ ] expose per-turn stream cleanup and provider lifecycle failures as typed events.

## M2 — reproducible quality baseline

Status: active. Deterministic multi-turn benchmarks and replay infrastructure
are shipped; consented real-device corpus coverage is the remaining gate.

### Implemented foundation

- [x] protocol v1 golden JSON compatibility fixture;
- [x] replay manifests with checksum, license, provenance, privacy, and expected outcomes;
- [x] local synthetic clean, quiet, noisy, short, backchannel, simulated-far-field, and no-speech controls;
- [x] standalone labeled VAD benchmark plus shared-session replay with JSON/JUnit/HTML reports;
- [x] `ova bench` multi-turn harness (`default`, `barge-in-stress`, `fault-injection`) reporting P50/P95/P99 latency, cancel latency, backchannel/echo false-interrupt rate, and interrupted-history reconciliation rate;
- [x] 100-round single-session task-leak gate and 50-session concurrency gate.

### Remaining M2 work

- [ ] add consented, human-reviewed physical-device recordings (near/far-field, noisy, barge-in, echo, headset vs. speakerphone);
- [ ] define train/tune/evaluation corpus split so thresholds are never tuned on the held-out set;
- [ ] add a 30-minute wall-clock single-session endurance soak gate;
- [ ] define numeric release thresholds for false start, miss, endpoint P95, stale output, and task leaks.

## M3 — natural turn taking

Status: active. Core decision engine, browser wiring, and interrupted-history
reconciliation are shipped; acoustic/prosodic ML turn-taking is next.

- [x] replaceable semantic turn detector contract (`TurnDecisionEngine` + `TurnDecisionEvent`);
- [x] `LocalRuleTurnEngine` and `TurnPilotBridgeAdapter` wired into `AgentSession`, `VoiceAgent`, and browser server (enabled by default, `--no-smart-turn` to opt out);
- [x] backchannel ignore, echo suppression, and deliberate barge-in gating;
- [x] playout-confirmed interrupted history reconciliation (`record_interrupted_played_history`);
- [ ] compare transcript-based and local ONNX acoustic-semantic turn models (e.g., TurnPilot / Smart Turn v2) on held-out noisy and Chinese/English conversational audio;
- [ ] adaptive `min_delay` / `max_delay` endpointing controlled by semantic completion confidence;
- [ ] cancellable preemptive LLM generation behind an explicit experiment flag.

## M4 — provider and transport ecosystem

Status: next.

- [x] zero-core-dependency `OpenAICompatibleLlm` SSE streaming adapter (OpenAI, DeepSeek, Qwen, Groq, SiliconFlow, vLLM, Ollama `/v1`);
- [x] `AsyncStreamingAsr` + `ThreadedAsyncAsrAdapter` non-blocking ASR contract;
- [x] `StreamingInputTTSProvider` (dual-stream text→audio) and `RealtimeSpeechProvider` (native S2S) protocol contracts;
- [x] first concrete `StreamingInputTTSProvider` adapter (`WebSocketStreamingTTSProvider` supporting `json-pcm`, `cosyvoice`, `cartesia`, and `elevenlabs` with native cancel; live endpoint latency measurement pending);
- [ ] first concrete `RealtimeSpeechProvider` adapter (OpenAI Realtime API / Gemini Live);
- [ ] experimental WebRTC transport sharing the same `AgentSession` core;
- [ ] provider conformance test kit and compatibility matrix;
- [ ] OpenTelemetry-compatible metrics export, auth/TLS, graceful shutdown, and deployment runbook.

## M5 — agentic voice

Status: in progress (tool-calling runtime shipped; MCP and durable policy pending).

- [x] streaming LLM tool-calling contract (`ToolDefinition`, `ToolCall`, `ToolResult`, `ToolCallingLLMProvider`) with mid-tool barge-in cancellation (`85eb3e3`);
- [ ] MCP interfaces with explicit turn-cancellation semantics;
- [ ] durable confirmation policy for destructive or high-impact actions;
- [ ] interruptible tool-progress speech separated from tool execution ownership;
- [ ] conversation-memory boundaries, retention controls, and redaction hooks;
- [ ] one maintained non-demo reference application.

## Release gates

### `0.2.0` (clean DX + Smart Turn + OpenAI-compatible + `ova bench`)

- [x] zero-legacy public surface (`VoiceAgent`, `AgentSession`, `BrowserServerConfig`, `OpenAICompatibleLlm`, `TurnDecisionEngine`);
- [x] `ova bench` passing `default`, `barge-in-stress`, and `fault-injection` with 0 stale events and 0% backchannel/echo false-interrupt rate;
- [ ] full host CI matrix (`uv run mypy src && uv run pytest`) green across Python 3.10–3.13;
- [ ] one consented physical-device conversation smoke recorded per [15-minute path](first-conversation.md).

### `1.0.0`

- stable Python API and versioned client protocol;
- one session core across WebSocket and WebRTC transports;
- held-out quality and reproducible latency baselines;
- two providers per cascaded stage plus at least one native S2S adapter;
- security, observability, graceful shutdown, and rollback guidance.
