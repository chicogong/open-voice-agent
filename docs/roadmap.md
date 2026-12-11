# Roadmap

This is the canonical feature backlog for Open Voice Agent. It is ordered by
correctness and evidence, not provider count. Checked items exist on the current
development branch; unchecked items are plans, not product claims.

## Priority snapshot

| Order | Milestone | Status | Outcome |
| --- | --- | --- | --- |
| M0 | Executable local cascade | complete | one interruptible browser path with real local adapters and layered tests |
| M1 | Stable session surface | current | typed construction, one event boundary, smaller assembly modules, adapter conformance |
| M2 | Reproducible quality baseline | next, partly implemented | consented device corpus, stage percentiles, faults, endurance |
| M3 | Natural turn taking | later | semantic completion, backchannel and false-interruption recovery |
| M4 | Provider and transport ecosystem | later | second providers, WebRTC, observability, deployment controls |
| M5 | Agentic voice | deferred | tools and MCP with cancellation, confirmation, privacy, and handoff semantics |

Work may proceed in parallel only when it does not weaken an earlier milestone's
invariants. In particular, a new provider, transport, or tool does not outrank
turn correctness, cancellation, playback truth, or reproducible evidence.

## M0 — executable local cascade

Status: complete for the pre-alpha baseline.

- [x] typed round lifecycle and terminal states;
- [x] turn-scoped cancellation and stale-event rejection;
- [x] generated, sent, and browser-acknowledged audio ledger;
- [x] canonical PCM16 frames and stateful 48kHz-to-16kHz normalization;
- [x] pinned Silero VAD with adaptive acoustic endpoint policy and pre-roll;
- [x] local browser microphone, AudioWorklet, WebSocket, and diagnostics UI;
- [x] streaming X-ASR, Ollama/Qwen3, and Kokoro adapters;
- [x] browser barge-in cancellation and playback acknowledgements;
- [x] monotonic turn timeline through browser playback completion;
- [x] browser protocol v1 negotiation and typed inbound/outbound messages;
- [x] typed provider capabilities, warmup, ownership, and reverse close;
- [x] one transport-neutral `AgentSession` for live, response, and replay work;
- [x] deterministic, real-model, and Chromium evidence layers;
- [x] read-only GitHub CI for lint, typing, coverage, build, isolated import, and Python 3.10–3.13;
- [x] English and Simplified Chinese README entrypoints.
- [x] fixed read-only `ova doctor` preflight and `ova start` local profile;
- [x] one 15-minute physical-conversation and barge-in evidence contract;
- [x] one-command warm cached software cascade with a 60-second hard budget;

Boundary: `SessionRuntime` still exposes a batch-ASR compatibility input while
live and replay paths use streaming ASR. The Python API and browser protocol are
experimental. The browser server is local diagnostics software, not a remote
deployment surface.

## M1 — stable session surface

Status: current. Do these before expanding the provider catalog.

### P0: configuration and events

- [x] introduce immutable `AgentSessionConfig` and `TurnPolicy`;
- [x] add typed `AgentProviders` construction and use it in the browser session factory;
- [ ] add typed configuration owned by each concrete provider adapter;
- [x] deliver session lifecycle, turn state, assistant text, playback, cancellation, policy rejection, provider error, and latency to one typed, isolated `SessionEventSink`;
- [ ] expose per-turn stream cleanup and lifecycle failures as typed events;
- [x] add a public third-party adapter example that passes lint, typing, and execution tests without internal imports.

### P1: package ownership

- [ ] split browser session routing, wire protocol, server assembly, and security concerns;
- [ ] split CLI argument parsing from command implementations;
- [x] document supported public imports and add compatibility/deprecation notes for moved symbols;
- [ ] remove `StreamingTurnCoordinator` after one documented compatibility window;
- [ ] name batch transcription separately from the streaming STT contract.

Acceptance:

- one session implementation owns every live turn;
- configuration can replace a provider without transport-specific arguments;
- disconnect and barge-in leave no LLM, TTS, ASR-stream, or transport tasks alive;
- a third-party adapter passes typing, lifecycle, cancellation, and failure tests;
- the default suite retains at least 90% branch-aware source coverage and strict mypy passes.

## M2 — reproducible quality baseline

Status: next. Manifest, report, and synthetic-control infrastructure already
exists; real-device coverage and operational gates do not.

### Implemented foundation

- [x] protocol v1 golden JSON compatibility fixture;
- [x] replay manifests with checksum, license, provenance, privacy, and expected outcomes;
- [x] local-only synthetic clean, quiet, noisy, short, backchannel, simulated-far-field, and no-speech controls;
- [x] VAD coverage, false-positive time, false starts, misses, onset, and endpoint delay;
- [x] standalone labeled VAD benchmark plus shared-session replay;
- [x] JSON, JUnit XML, and self-contained HTML reports.

### P0: missing evidence

- [ ] add consented, human-reviewed clean, quiet, far-field, noisy, short, barge-in, backchannel, echo, and device-route recordings;
- [ ] define train/tune/evaluation separation so thresholds are not tuned on the reported evaluation set;
- [ ] report cold/warm P50, P95, and P99 for VAD, ASR final, LLM first text, TTS first audio, send, schedule, and playback;
- [ ] record hardware, operating system, model checksum, warmth, sample count, and concurrency in every latency report.

### P1: reliability gates

- [ ] add packet delay, jitter, half-close, disconnect, slow-provider, and slow-playback fault injection;
- [x] add a fast 100-round single-session task-leak gate;
- [ ] add a 30-minute wall-clock single-session endurance gate;
- [x] add a bounded 50-session fake-provider concurrency gate and task-growth assertion;
- [ ] define release thresholds for false start, miss, endpoint P95, stale output, and task leaks.

Acceptance:

- every VAD or endpoint-policy change is compared against the same held-out corpus;
- latency comparisons are reproducible on named reference hardware;
- no interrupted turn emits non-fade audio after its cancellation boundary;
- generated reports contain no credentials, private paths, or redistributable copies of private audio;
- endurance and concurrency gates finish without cross-turn events or unbounded task/resource growth.

## M3 — natural turn taking

Status: later. Acoustic silence remains the implemented completion signal.

- [ ] define a replaceable semantic turn detector contract;
- [ ] compare transcript-based and local-model completion detectors;
- [ ] control minimum and maximum endpoint delay with semantic confidence;
- [ ] distinguish deliberate barge-in, backchannel, echo, and false interruption;
- [ ] add interruption grace, recovery/resume policy, and confirmation events;
- [ ] evaluate preemptive LLM generation behind a cancellable experiment flag.

Acceptance:

- false interruptions improve without unacceptable endpoint P95 regression;
- a backchannel does not erase a valid assistant turn by default;
- recovery never replays audio already acknowledged as played;
- policy decisions and confidence are visible in the event timeline.

## M4 — provider and transport ecosystem

Status: later. Contract quality comes before integration count.

- [ ] publish provider conformance tests and a compatibility matrix;
- [ ] add at least one second STT, LLM, and TTS implementation;
- [ ] add an OpenAI-compatible LLM and one cloud streaming speech option;
- [ ] add an experimental WebRTC transport using the same session core;
- [ ] define reconnect/resume identity and backpressure policy;
- [ ] add structured logging and OpenTelemetry-compatible metrics export;
- [ ] document authentication, TLS, limits, deployment, graceful shutdown, and rollback.

Acceptance:

- adapters swap through configuration without transport changes;
- WebSocket and WebRTC preserve the same turn, cancellation, and playback invariants;
- the remote transport has a threat model and operational runbook;
- named concurrency and endurance targets pass on reference hardware.

## M5 — agentic voice

Status: deferred until M1–M3 semantics are stable.

- [ ] tool and MCP interfaces with explicit turn-cancellation behavior;
- [ ] confirmation policy for destructive or high-impact actions;
- [ ] interruptible tool-progress speech separated from tool execution ownership;
- [ ] conversation-memory boundaries, retention controls, and redaction hooks;
- [ ] handoff, structured workflows, and multilingual correction;
- [ ] one maintained reference application beyond the diagnostics UI.

Acceptance:

- a cancelled turn cannot execute or announce a stale tool result;
- confirmation state remains durable and testable across interruptions;
- sensitive tool inputs are excluded from default audio and transcript logs;
- the reference application passes scripted behavior and real-audio E2E suites.

## Release gates

### `0.1.0` alpha

- M1 public construction and event surfaces are documented and contract-tested;
- CI, package build, isolated import, deterministic suite, and named real-model smoke gates pass;
- one consented physical-device smoke records input/output route and evidence limits;
- [x] protocol and API compatibility policy for the `0.x` line is documented;
- security documentation continues to forbid unsupported public exposure.

### `1.0.0`

- stable Python API and versioned client protocol;
- one session core across supported transports;
- held-out quality and reproducible latency baselines;
- complete dependency, model, and test-data provenance;
- authentication, graceful shutdown, observability, incident, and rollback guidance;
- two providers per cascaded stage, or a documented reason for an exception;
- one non-demo application validated under sustained real use.

## Explicitly not now

- a graphical workflow builder;
- copying a large framework's plugin catalog;
- public cloud hosting before the remote transport security gate exists;
- threshold tuning without labeled held-out replay evidence;
- claiming physical audio quality from synthetic samples or headless playback;
- tools or MCP before cancellation and confirmation ownership is explicit.
