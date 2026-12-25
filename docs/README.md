# Documentation

This directory is the technical and strategic source of truth for Open Voice
Agent. Pick the layer that matches what you need.

## Choose a path

| I want to... | Start here | Then read |
| --- | --- | --- |
| use Xiao O on macOS | [Desktop Guide](desktop-guide.md) | [Validation](desktop-validation.md), [Open-source options](desktop-reuse.md) |
| audit desktop source reuse | [Build 5 source inventory](desktop-upstreams.md) | [Third-party notices](../companions/macos-overlay/THIRD_PARTY_NOTICES.txt) |
| plan desktop releases | [Desktop strategy](desktop-strategy.md) | [Release sequence](roadmap.md) |
| try the 10-line Python API or local browser UI | [Project README](../README.md) | [API design](api-design.md), [Testing](testing.md) |
| complete a first physical conversation | [15-minute path](first-conversation.md) | [Testing](testing.md), [Security](../SECURITY.md) |
| understand turn ownership, barge-in, and Smart Turn | [Architecture](architecture.md) | [TurnPilot integration & benchmarks](turnpilot-integration-and-benchmarks.md), [Protocol](protocol.md) |
| build or swap an ASR / LLM / TTS / Turn provider | [Provider contracts](providers.md) | [API design](api-design.md), [Contributing](../CONTRIBUTING.md) |
| run multi-turn barge-in, backchannel, or VAD benchmarks | [Testing](testing.md) | [Replay](replay.md), [VAD validation](vad-validation.md) |
| understand 2026 strategy and competitive positioning | [Voice stack strategy RFC (2026-12)](rfc-voice-stack-strategy-2026-12.md) | [Open-source landscape](open-source-landscape.md), [Roadmap](roadmap.md) |

## Authority and freshness

- Executable code and contract tests win whenever prose disagrees with behavior.
- [Roadmap](roadmap.md) is the single canonical feature backlog.
- Validation documents record named evidence and its limits; synthetic or
  browser results never substitute for physical-device validation.
- `README.md` and `README.zh-CN.md` are equal user entrypoints; technical docs
  under `docs/` stay canonical in English to avoid drift.

## Four-layer document map

### 1. Strategy and roadmap

- [Benchmarks & Framework Comparison (2026)](benchmarks-and-comparison.md) — local 4-model (`1,574 ms`), L20 streaming TTS (`692 ms`), full L40+L20 (`343 ms`), `Qwen3.5-4B-FP8` Vision→TTS (`457 ms`) & 4K GUI grounding vs Skydive, Pipecat, LiveKit, Agent S, Cua, and Skyvern.
- [Knowledge & Memory Architecture](knowledge-and-memory.md) — SQLite FTS5 incremental indexing, `HybridKnowledgeRetriever`, provenance/TTL memory, and native tools.
- [macOS L1 Floating Guide Companion](../companions/macos-overlay/README.md) — zero-dependency Swift 6 / AppKit click-through overlay (`ova-overlay`).
- [Voice stack strategy RFC (2026-12)](rfc-voice-stack-strategy-2026-12.md) — 2026 technical positioning, latency budget, and architecture bets.
- [Open-source landscape (2026)](open-source-landscape.md) — comparison with LiveKit Agents, Pipecat, FastRTC, HF speech-to-speech, TEN, and evaluation suites.
- [Roadmap](roadmap.md) — M0–M5 milestones, current status, and release gates.
- [30-day decision memo](30-day-decision-memo.md) — historical investment framing.
- [Provider and model resources](resources.md) — candidate models and provenance notes.

### 2. Runtime, API, and protocol

- [Architecture](architecture.md) — ownership, round state machine, VAD, and browser input.
- [API design](api-design.md) — canonical public surfaces (`VoiceAgent`, `AgentSession`, `BrowserServerConfig`, `TurnDecisionEngine`, `OpenAICompatibleLlm`).
- [API compatibility](api-compatibility.md) — `0.x` change rules and removed pre-alpha shims.
- [Protocol](protocol.md) — browser WebSocket v1 messages and ordering rules.
- [Provider contracts](providers.md) — capabilities, lifecycle, streaming ASR/TTS, and S2S protocols.
- [TurnPilot integration & benchmarks](turnpilot-integration-and-benchmarks.md) — `TurnDecisionEngine` architecture and benchmark design.

### 3. Testing, replay, and benchmarks

- [Testing](testing.md) — CI, unit, model, browser, `ova bench`, endurance, and quality gates.
- [Replay](replay.md) — corpus manifest schema and deterministic execution.
- [15-minute physical conversation](first-conversation.md) — fixed profile, device routes, barge-in, and recovery contract.
- [Physical acceptance HOLD](evidence/physical-acceptance-hold.md) — verified local evidence and remaining manual rerun gate.

### 4. Stage validation evidence

- [VAD validation](vad-validation.md) and [VAD control corpus](vad-corpus.md).
- [ASR](asr-validation.md), [LLM](llm-validation.md), [TTS](tts-validation.md), [browser](browser-validation.md), and [latency](latency-validation.md) validation.
