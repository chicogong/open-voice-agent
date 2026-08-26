# Documentation

This directory is the technical source of truth for Open Voice Agent. Start
with the path that matches the work you want to do; do not read every document
in order.

## Choose a path

| I want to... | Start here | Then read |
| --- | --- | --- |
| complete a first physical conversation | [15-minute path](first-conversation.md) | [Testing](testing.md), [Security](../SECURITY.md) |
| run or customize the local voice cascade | [Project README](../README.md) | [Testing](testing.md), [Security](../SECURITY.md) |
| understand turn ownership and interruption | [Architecture](architecture.md) | [Protocol](protocol.md), [Latency](latency-validation.md) |
| build or replace a provider | [Provider contracts](providers.md) | [API design](api-design.md), [Contributing](../CONTRIBUTING.md) |
| change VAD or endpoint behavior | [VAD validation](vad-validation.md) | [Control corpus](vad-corpus.md), [Replay](replay.md) |
| reproduce ASR, LLM, or TTS evidence | [Testing](testing.md) | [ASR](asr-validation.md), [LLM](llm-validation.md), [TTS](tts-validation.md) |
| see what is implemented next | [Roadmap](roadmap.md) | [API design](api-design.md) |
| compare related open-source projects | [Open-source landscape](open-source-landscape.md) | [Provider resources](resources.md) |

## Authority and freshness

- Executable code and contract tests win when prose disagrees with behavior.
- [Roadmap](roadmap.md) is the only canonical feature backlog. Other documents
  may explain a missing capability but should link to the roadmap instead of
  maintaining a second TODO list.
- Validation documents record named evidence and its limits. A historical
  result is not proof that a later commit, model, machine, or physical device
  still behaves the same way.
- `README.md` and `README.zh-CN.md` are equal user entrypoints. Technical
  documents are currently canonical in English to keep contract details from
  drifting across multiple copies.

## Document map

### Runtime and interfaces

- [Architecture](architecture.md) — ownership, state, rounds, VAD, and browser input.
- [API design](api-design.md) — current callable surfaces and the target stable facade.
- [API compatibility](api-compatibility.md) — supported imports, `0.x` change rules, and current aliases.
- [Protocol](protocol.md) — browser WebSocket v1 messages and ordering rules.
- [Provider contracts](providers.md) — capabilities, lifecycle, and adapter rules.

### Evaluation and evidence

- [15-minute physical conversation](first-conversation.md) — fixed profile,
  timing, device routes, barge-in, redaction, and recovery contract.
- [Physical acceptance HOLD](evidence/physical-acceptance-hold.md) — verified
  local evidence, environment blockers, and the remaining manual rerun gate.
- [Testing](testing.md) — CI, unit, model, browser, device, endurance, and quality gates.
- [Replay](replay.md) — corpus manifest and deterministic execution.
- [VAD validation](vad-validation.md) and [VAD corpus](vad-corpus.md).
- [ASR](asr-validation.md), [LLM](llm-validation.md), [TTS](tts-validation.md),
  [browser](browser-validation.md), and [latency](latency-validation.md) validation.

### Planning and research

- [Roadmap](roadmap.md) — current priorities, milestones, TODOs, and release gates.
- [30-day decision memo](30-day-decision-memo.md) — mutually exclusive options
  for the next investment; decision input, not an approved backlog.
- [Open-source landscape](open-source-landscape.md) — architectural comparisons.
- [Provider resources](resources.md) — candidate implementations and provenance notes.
