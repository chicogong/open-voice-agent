# Open-source Landscape (2026)

Reviewed against upstream repositories, releases, and papers through December
2026. This is a strategic and architectural input for Open Voice Agent, not a
dependency list.

## 1. Framework landscape

| Project | Core strengths (2026) | Trade-offs & constraints | What Open Voice Agent adopts vs. avoids |
| --- | --- | --- | --- |
| [LiveKit Agents](https://github.com/livekit/agents) | Unified `AgentSession`, multimodal audio+text Turn Detector (`min_delay`/`max_delay`), `0.5s` pre-roll, preemptive generation, adaptive interruption, native `realtime_llm` (OpenAI Realtime, Gemini Live, Fish Audio) | Turn-detection models carry a license restriction limiting use to LiveKit Agents; tightly coupled to LiveKit RTC infrastructure for production deployment | **Adopt**: unified `AgentSession`, playout-reconciled history, semantic turn gating, `RealtimeSpeechProvider` contract. **Avoid**: WebRTC/cloud lock-in and non-permissive turn-model licenses |
| [Pipecat](https://github.com/pipecat-ai/pipecat) (BSD-2-Clause) | Mature frame/pipeline processor graph, Smart Turn (`vad_start_seconds` buffering), Pipecat Evals running the exact production pipeline, huge provider catalog | Heavy dependency surface and pipeline-wiring boilerplate for simple local setups | **Adopt**: canonical frame contracts, production-pipeline evals (`ova bench`), clean transport/provider separation. **Avoid**: heavy core dependency tree or premature plugin sprawl |
| [FastRTC](https://github.com/gradio-app/fastrtc) | 10-line DX (`Stream` + `ReplyOnPause` on FastAPI), instant browser UI | Basic VAD-only turn-taking; lacks turn-scoped cancellation ledgers, playout-confirmed history, and backchannel gating | **Adopt**: 10-line `VoiceAgent` onboarding DX. **Avoid**: simplistic pause-only turn handling |
| [HF speech-to-speech](https://github.com/huggingface/speech-to-speech) (Apache 2.0) | Fully offline cascaded stack, OpenAI Realtime API-compatible server mode | Less structured session lifecycle, event sink, and barge-in verification | **Adopt**: local-first offline execution and standard OpenAI-compatible protocol ergonomics |
| [TEN Framework](https://github.com/TEN-framework/ten-framework) | Polyglot extension graph (Go I/O + Python AI + TS UI), fast `tman` onboarding, modular VAD/turn extensions | Multi-language graph complexity and extra license conditions | **Adopt**: clean modular boundaries. **Avoid**: multi-runtime graph overhead before transport/session semantics are frozen |
| [Vocode](https://github.com/vocodedev/vocode-core) & [Bolna](https://github.com/bolna-ai/bolna) | Legible 5-part conversation mental model (Vocode); sequence-scoped audio gating and interruption grace windows (Bolna) | Narrower verification and replay tooling | **Adopt**: legible top-level mental model (`VoiceAgent`) + sequence-scoped cancellation & playback ledger |
| [Moshi](https://github.com/kyutai-labs/moshi) | Native full-duplex speech-to-speech model | Single-model architecture | **Adopt**: keep `RealtimeSpeechProvider` ready for native full-duplex models without coupling core runtime to one model |

## 2. Evaluation & turn-taking research (2025–2026)

- **Bimodal EOT latency**: Semantic turn-taking produces a bimodal delay
  distribution (fast commit vs. wait-for-continuation). Reporting only P50 hides
  P90/P95/P99 tails — which is why `ova bench` reports P50, P95, and P99
  explicitly.
- **Noise fragility**: Russell & Harte (Interspeech 2025) show predictive
  turn-taking accuracy can drop from ~84% to ~52% under 10 dB background music
  noise. Acoustic VAD + semantic turn detectors must be evaluated on noisy and
  held-out real-device corpora, never tuned blindly on clean studio audio.
- **Evaluation ecosystem**: DeepEval, ServiceNow EVA (MIT, 2026),
  Full-Duplex-Bench (Lin et al., 2025: takeover rate, backchannel timing, smooth
  turn-taking latency), and Speechmatics' 5-layer testing model all converge on
  the same principle: test the exact production session loop across
  multi-turn barge-in, backchannel, and fault injection — not isolated unit mocks.

## 3. Open Voice Agent's strategic positioning

Open Voice Agent is **not** trying to out-plugin Pipecat or replace LiveKit's
hosted WebRTC SFU. Its defensible niche is:

1. **Zero-core-dependency, MIT-licensed runtime kernel**: `dependencies = []`,
   pure-Python async core (`AgentSession`, `RoundController`, `PlaybackLedger`,
   `TurnDecisionEngine`) that imports cleanly in milliseconds without `numpy` or
   heavy ML runtimes.
2. **Playout-truth interruption semantics**: Generated, sent, and
   browser-acknowledged-played audio are tracked separately; interrupted turns
   reconcile conversation history strictly from what the user actually heard.
3. **Permissive, pluggable Smart Turn**: `TurnDecisionEngine` ships enabled by
   default (`LocalRuleTurnEngine` + `TurnPilotBridgeAdapter`) with zero vendor
   or license lock-in.
4. **10-line DX + production-grade verification**: `VoiceAgent.from_env()` /
   `VoiceAgent.mock()` for rapid onboarding, paired with `ova bench`
   (`default`, `barge-in-stress`, `fault-injection`) and deterministic replay
   manifests for regression proof.

## 4. Current stack vs. next validation

| Layer | Current implementation | Next validation / expansion |
| --- | --- | --- |
| Input normalization | Stateful SoXR PCM16 -> mono 16kHz + 1024-sample AudioWorklet | Physical speakerphone/headset echo & clock-drift corpus |
| Acoustic VAD | Pinned Silero VAD v6.2.1 ONNX + adaptive hysteresis | Held-out consented real-device corpus |
| Turn-taking | `TurnDecisionEngine` (`LocalRuleTurnEngine` / `TurnPilotBridgeAdapter`), default-on | Local ONNX acoustic-semantic model comparison under 10 dB noise |
| Streaming ASR | `AsyncStreamingAsr` + `ThreadedAsyncAsrAdapter` + X-ASR / ffvoice | Native async streaming STT + CER/WER corpus |
| Streaming LLM | `OllamaStreamingLlm` + zero-dep `OpenAICompatibleLlm` (OpenAI/DeepSeek/Qwen/Groq/vLLM) | Preemptive generation experiment + long-turn latency |
| Streaming TTS | Kokoro int8 + `StreamingInputTTSProvider` dual-stream contract | First concrete dual-stream WebSocket/HTTP TTS adapter |
| Native S2S | `RealtimeSpeechProvider` protocol contract | OpenAI Realtime / Gemini Live adapter |
| Verification | `ova demo`, `ova quickstart --golden-run`, `ova bench`, replay manifests | 30-minute endurance soak + consented physical device matrix |

## References

- [LiveKit Agents — Turns and interruptions](https://docs.livekit.io/agents/logic/turns/)
- [LiveKit Agents releases](https://github.com/livekit/agents/releases)
- [Pipecat changelog](https://github.com/pipecat-ai/pipecat/blob/main/CHANGELOG.md)
- [FastRTC vs. HF speech-to-speech](https://faun.dev/toolbox/fastrtc-vs-speech-to-speech/)
- [TEN Framework getting started](https://theten.ai/blog/get-started-with-ten-framework/)
- [Open-source voice AI evaluation tools (DeepEval / EVA / Pipecat Evals)](https://deepeval.com/blog/top-5-open-source-voice-ai-evaluation-tools)
- [Voice agent testing platforms (Speechmatics 5-layer model)](https://www.speechmatics.com/company/articles-and-news/de-risk-your-voice-agent-11-best-voice-agent-testing-platforms)
- [LiveKit voice agent testing guide](https://www.evalgent.com/blog/livekit-voice-agent-testing-guide)
- [Open-source voice AI agent frameworks (2026)](https://www.vaquill.ai/blog/open-source-voice-ai-agent-frameworks)
