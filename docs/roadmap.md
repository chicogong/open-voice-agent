# Roadmap

The roadmap is ordered by correctness and evidence, not by provider count.
Checked items are implemented in the repository; unchecked items are plans.

## Current baseline — executable local cascade

- [x] typed round lifecycle and terminal states;
- [x] turn-scoped cancellation and stale-event rejection;
- [x] generated/sent/played audio ledger;
- [x] canonical PCM16 frames and stateful 48kHz-to-16kHz normalization;
- [x] pinned Silero VAD with adaptive acoustic endpoint policy and pre-roll;
- [x] local browser microphone, AudioWorklet, WebSocket, and diagnostics UI;
- [x] streaming X-ASR, Ollama/Qwen3, and Kokoro adapters;
- [x] browser barge-in cancellation and playback acknowledgements;
- [x] monotonic turn timeline through browser playback completion;
- [x] browser protocol v1 negotiation and typed inbound controls;
- [x] typed provider stages, capabilities, and optional lifecycle contracts;
- [x] deterministic provider validation, warmup, ownership, and reverse close management;
- [x] browser LLM/TTS coordination moved into transport-neutral `AgentSession`;
- [x] browser streaming ASR ownership and lifecycle moved into `AgentSession`;
- [x] deterministic replay and batch response execution reuse the session core;
- [x] deterministic, real-model, and Chromium test layers;
- [x] read-only GitHub CI for lint, typing, coverage, build, isolated import, and Python compatibility;
- [x] English and Simplified Chinese README entrypoints.

Known boundary: `SessionRuntime` retains a batch-ASR compatibility adapter,
while live and replay paths use streaming ASR. The browser protocol and Python
API remain experimental.

## Phase 1 — one stable session core

Objective: remove duplicate definitions of turn ownership before adding more
features.

- [x] replace the ambiguous batch ASR boundary with streaming ASR in the live session core;
- [ ] introduce typed `AgentSessionConfig`, `TurnPolicy`, and provider configs;
- [x] move browser LLM/TTS coordination from `llm/` into a provider-neutral session facade;
- [x] make deterministic response execution, replay runner, and browser use the same session core;
- [ ] centralize typed events and latency metrics on one event bus;
- [ ] split browser session, protocol, server assembly, and security concerns;
- [ ] split CLI parsing from command implementations;
- [x] migrate streaming ASR ownership and lifecycle into `AgentSession`;
- [ ] add compatibility imports and deprecation notes for moved symbols.

Acceptance:

- one session implementation owns every live turn;
- a third-party adapter passes contract tests without importing internals;
- disconnect and barge-in leave no LLM, TTS, or transport tasks alive;
- default tests retain at least 90% coverage and strict mypy passes.

## Phase 2 — versioned protocol and evaluation kit

Objective: make performance and behavior changes comparable rather than anecdotal.

- [x] complete typed outbound wire messages and define protocol v1 compatibility rules;
- [x] add a golden JSON fixture and runtime-to-wire compatibility tests;
- [x] create a manifest-based replay corpus format with license/provenance fields;
- [ ] label clean, quiet, far-field, noisy, short, barge-in, and backchannel audio;
- [x] generate local-only synthetic clean, quiet, noisy, short, backchannel, simulated-far-field, and no-speech controls;
- [ ] add consented human-reviewed microphone, room, echo, and device-route labels;
- [x] report false start, miss, endpoint delay, coverage, and interruption outcomes;
- [x] execute fully labeled VAD manifests directly from the CLI with portable reports;
- [x] execute manifest WAV cases through the shared Replay core;
- [x] emit JSON, JUnit, and self-contained HTML reports;
- [ ] report warm/cold P50, P95, and P99 latency by stage;
- [ ] add packet delay, jitter, disconnect, and slow-playback fault injection;
- [ ] add 30-minute endurance and bounded concurrency gates.

Acceptance:

- every VAD policy change is compared against the same labeled corpus;
- latency reports state hardware, model checksum, warmth, sample, and concurrency;
- protocol compatibility is tested independently from the UI;
- generated artifacts contain no private recordings or credentials.

## Phase 3 — natural turn taking

Objective: stop treating acoustic silence as semantic completion.

- [ ] define a replaceable semantic turn detector contract;
- [ ] compare transcript-based and local-model completion detectors;
- [ ] add min/max endpoint delay controlled by semantic confidence;
- [ ] distinguish deliberate barge-in, backchannel, echo, and false interruption;
- [ ] add interruption grace, recovery/resume policy, and confirmation events;
- [ ] evaluate preemptive LLM generation behind a cancellable experiment flag;
- [ ] add echo and device-route test scenarios.

Acceptance:

- fewer false interruptions without unacceptable endpoint P95 regression;
- a backchannel does not erase a valid assistant turn by default;
- recovery never replays audio already acknowledged as played;
- policy decisions and confidence are observable in the event timeline.

## Phase 4 — provider and transport ecosystem

Objective: prove the contracts are genuinely replaceable.

- [ ] add at least one second STT, LLM, and TTS implementation;
- [ ] publish provider conformance tests and a compatibility matrix;
- [ ] add OpenAI-compatible LLM and one cloud streaming speech option;
- [ ] add an experimental WebRTC transport with the same session core;
- [ ] add reconnect/resume identity and backpressure policy;
- [ ] add structured logging and OpenTelemetry-compatible metrics export;
- [ ] document deployment, authentication, TLS, rate limits, and graceful shutdown.

Acceptance:

- stage adapters can be swapped from configuration without transport changes;
- WebSocket and WebRTC produce equivalent turn/playback invariants;
- production transport threat model and operational runbook exist;
- concurrency and endurance targets are met on named reference hardware.

## Phase 5 — agentic voice

Objective: add actions only after voice-turn correctness is stable.

- [ ] tool and MCP interfaces with explicit cancellation semantics;
- [ ] confirmation policy for destructive or high-impact actions;
- [ ] tool-progress speech that can be interrupted without cancelling unrelated work;
- [ ] conversation memory boundaries and redaction hooks;
- [ ] handoff, structured workflows, and multilingual translation correction;
- [ ] one maintained reference application beyond the diagnostics UI.

Acceptance:

- cancelled turns cannot execute or announce stale tool results;
- confirmation state is durable and testable across interruptions;
- sensitive tool inputs are excluded from default audio/transcript logs;
- reference application passes scripted behavior and real audio E2E suites.

## v1.0 entry criteria

- stable documented Python API and versioned client protocol;
- one session core across supported transports;
- reproducible quality and latency baselines;
- complete dependency, model, and test-data provenance;
- authentication, graceful shutdown, observability, and rollback guidance;
- two providers per cascaded stage or a documented reason for an exception;
- one non-demo application validated under sustained use.

## Explicitly not now

- a graphical workflow builder;
- copying a large framework's plugin catalog;
- public cloud hosting before the local runtime and protocol stabilize;
- threshold tuning without labeled replay evidence;
- claiming physical audio quality from headless browser playback alone.
