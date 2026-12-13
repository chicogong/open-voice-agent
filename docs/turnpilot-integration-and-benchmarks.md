# TurnPilot Integration Boundary & Competitive Benchmark Spec

This document defines the architectural boundary between **Open Voice Agent** (the host voice runtime) and **TurnPilot** (or any replaceable `TurnDecisionEngine`), together with the standardized latency and interruption benchmark matrix.

## 1. Host vs. Decision Engine Ownership Boundary

Open Voice Agent keeps all stateful side effects inside the host runtime, while delegating causal turn-taking judgment to a pure, side-effect-free `TurnDecisionEngine`:

| Responsibility | Owner | Rationale |
|---|---|---|
| Session lifecycle, `RoundController`, `round_id` identity | **Open Voice Agent** | Prevents stale provider callbacks from leaking across turns |
| `CancellationScope` and provider abort propagation | **Open Voice Agent** | Guarantees bounded teardown and zero task leaks |
| `PlaybackLedger` (sent vs. played audio ACK accounting) | **Open Voice Agent** | Never assumes the user heard unplayed TTS audio |
| Transport framing (WebSocket/WebRTC) & SoXR resampling | **Open Voice Agent** | Keeps acoustic/resampler state decoupled from turn logic |
| Causal turn-end (`COMMIT` / `WAIT`), barge-in grace, backchannel suppression | **`TurnDecisionEngine`** (`LocalRuleTurnEngine` or `TurnPilotBridgeAdapter`) | Side-effect-free, deterministic, and replayable against labeled corpora |

### Zero-Coupling Adapter Contract

`open_voice_agent.runtime.turn_bridge` exposes:

- `TurnDecisionEngine` (`Protocol`): `begin_turn`, `on_vad`, `on_transcript`, `on_semantic`, `on_assistant_state`, `evaluate`.
- `LocalRuleTurnEngine`: zero-dependency built-in fallback implementing acoustic pause commit, semantic fast-commit, barge-in grace window (`220ms`), echo ignore, and ZH/EN backchannel suppression.
- `TurnPilotBridgeAdapter`: lazily imports `turnpilot.adapters.bridge.TurnBridge` so Open Voice Agent stays dependency-free when TurnPilot is not installed, while unlocking TurnPilot's full causal policy and `ProvisionalActionGate` when available.

## 2. Stage-by-Stage Latency & Interruption Budget Targets

Every voice turn is instrumented with monotonic clocks (`runtime/latency.py`) and rendered in the browser studio latency breakdown bar:

| Stage / Metric | Target Budget | Measurement Anchor |
|---|---|---|
| Acoustic VAD + Endpointing | `<= 250 ms` (semantic fast-commit) / `<= 500 ms` (acoustic pause) | Speech end to `TurnDirective(COMMIT)` |
| Turn Decision Engine `evaluate()` | `< 1 ms` (sub-millisecond in-process) | `scripts/benchmark_turn_engine.py` |
| Streaming ASR Finalization | `<= 180 ms` | End of utterance to final transcript |
| LLM First Token (TTFT) | `<= 300 ms` (local Qwen3 / fast cloud) | Prompt dispatch to first token |
| TTS First Audio Chunk (TTFA) | `<= 200 ms` | First sentence flush to first PCM chunk |
| End-to-End Turn Latency (User Stop → First Audio) | `<= 950 ms` P50 / `<= 1400 ms` P95 | Browser playback start vs. user speech end |
| Barge-In Stop Latency | `<= 250 ms` | Sustained near-end speech start to playback halt ACK |

## 3. Competitive Differentiation Matrix

Grounded in `docs/open-source-landscape.md` architectural reviews:

| Dimension | LiveKit Agents | Pipecat | Bolna / TEN | **Open Voice Agent + TurnPilot** |
|---|---|---|---|---|
| Transport coupling | Tightly centered on LiveKit WebRTC | Multi-transport frame graph | Cloud / graph-oriented | **Local-first zero-cloud default**, transport-agnostic core |
| Turn-taking ownership | Session-owned built-in turn detector | Pipeline turn strategies | Grace-period / extension graph | **Side-effect-free `TurnDecisionEngine` protocol** with pluggable `TurnPilotBridgeAdapter` |
| Playback truthfulness | Transport playback hooks | Output transport frames | Sequence-scoped audio gating | **Explicit `PlaybackLedger`** separating generated, sent, and user-heard audio |
| Determinism & QA gates | Unit + cloud integration tests | Processor tests | Replay / extension tests | **50-session concurrency leak gate + offline causal replay + microsecond turn benchmark** |

## 4. Running the Local Verification & Benchmark

```bash
# Built-in fallback engine + live TurnPilot adapter tests (zero external install required)
PYTHONPATH=src:../turnpilot/src python3 -m unittest tests/test_turn_bridge.py -v

# 6-scenario turn-taking & decision latency benchmark
PYTHONPATH=src:../turnpilot/src python3 scripts/benchmark_turn_engine.py
```
