# Open-source Landscape

Reviewed against upstream repositories on 2026-08-10. This is an architecture
input, not a dependency list or a claim that every project has been run locally.

## Frameworks

| Project | Useful evidence | Decision for Open Voice Agent |
|---|---|---|
| [LiveKit Agents](https://github.com/livekit/agents) | VAD stream resampling, prewarmed Silero sessions, separate acoustic and semantic turn modes, dynamic endpoint delay, false-interruption recovery | Adopt the separation of acoustic VAD, semantic completion, and interruption policy; keep transport/provider contracts independent |
| [Pipecat](https://github.com/pipecat-ai/pipecat) | Stateful SoXR resampling, a four-state VAD analyzer, Silero adapter, and Smart Turn semantic completion | Adopt stateful chunk-safe resampling now; evaluate semantic turn detection only after the acoustic replay corpus exists |
| [TEN Framework](https://github.com/TEN-framework/ten-framework) | Extension-oriented realtime graph and examples for VAD/turn detection | Keep as an interoperability/reference candidate; do not add a dependency until exact component licenses and runtime fit are verified |
| [Vocode Core](https://github.com/vocodedev/vocode-core) | Provider abstractions and interruption-oriented conversation plumbing | Use as an adapter-API reference, not as the runtime base |
| [Bolna](https://github.com/bolna-ai/bolna) | Sequence-scoped audio gating, interruption grace periods, false-interruption handling, and playback timing | Continue the existing round scope plus playback-ledger design; add grace and false-interruption scenarios to replay tests |
| [Moshi](https://github.com/kyutai-labs/moshi) | Full-duplex speech-text model and streaming audio model components | Track as a future full-duplex provider class; do not shape the current cascaded runtime around one model architecture |

## VAD and turn-taking stack

| Layer | Current choice | Next validation |
|---|---|---|
| Input normalization | Stateful SoXR, mono/stereo PCM16 to mono 16kHz | Browser microphone/WebSocket end-to-end and clock drift |
| Acoustic VAD | Pinned Silero VAD v6.2.1 ONNX | Labeled near/far/noisy/barge-in microphone corpus |
| Streaming ASR | sherpa-onnx + pinned X-ASR zh/en 160ms int8 | Human-recorded CER/WER, hotwords, concurrency and device matrix |
| Streaming LLM | Ollama + Qwen3 4B Instruct | Long-turn quality, concurrency, keep-alive and OpenAI-compatible alternative |
| Streaming TTS | sherpa-onnx + Kokoro multi-lang v1.1 int8 | Human listening/MOS, voices, echo, concurrency, CosyVoice comparison |
| Endpoint policy | Local adaptive hysteresis and named historical profiles | Tune only from labeled replay metrics |
| Semantic turn completion | No implementation yet | Compare Smart Turn-style local ONNX and transcript-based detectors |
| Interruption correctness | Scoped cancellation plus sent/played ledger | False interruption resume, backchannel, grace window, slow playback ACK |

## What not to copy

- Do not couple the core lifecycle to WebRTC, a particular ASR, or a cloud.
- Do not treat acoustic silence as proof that a semantic turn is complete.
- Do not reset a resampler or recurrent VAD state at transport chunk boundaries.
- Do not claim a user heard audio merely because TTS generated or the server sent it.
- Do not import a framework wholesale before its license, cancellation behavior,
  clock handling, and failure modes pass focused contract tests.

## Immediate iteration order

1. Complete microphone input normalization and browser transport evidence.
2. Build and label the replay corpus before further threshold tuning.
3. ~~Add one streaming ASR adapter and latency timestamps.~~ Completed with a local sherpa-onnx adapter.
4. ~~Add one streaming LLM adapter with cancellation and latency evidence.~~ Completed with local Ollama.
5. Add semantic turn completion behind a replaceable interface.
6. Test false interruption recovery and backchannels before adding more providers.
