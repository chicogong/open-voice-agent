# Open-source Landscape

Reviewed against upstream repositories and official documentation on 2026-08-11. This is an architecture
input, not a dependency list or a claim that every project has been run locally.

## Frameworks

| Project | Useful evidence | Decision for Open Voice Agent |
|---|---|---|
| [LiveKit Agents](https://github.com/livekit/agents) | One `AgentSession` facade, provider plugins, per-stage metrics, semantic turn detection, adaptive interruption, tests and examples | Unify the two local orchestration paths; define provider lifecycle/capabilities and per-stage metrics without coupling the runtime to LiveKit |
| [Pipecat](https://github.com/pipecat-ai/pipecat) | Frame/pipeline processors, separate transports/services, optional extras, examples, metrics and many provider integrations | Keep canonical frames and separate transport/provider packages; add a conformance kit before growing integrations |
| [TEN Framework](https://github.com/TEN-framework/ten-framework) | Extension-oriented realtime graph, multi-language examples, VAD and turn-detection components | Keep as an extension-graph reference; avoid graph complexity before one stable session facade exists |
| [Vocode Core](https://github.com/vocodedev/vocode-core) | A simple five-part conversation model: transcriber, agent, synthesizer, input device, output device | Keep the README and construction API similarly legible while retaining stricter turn/playback semantics |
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

## Interface and documentation lessons

1. A single high-level session facade matters more than exposing every internal
   class. LiveKit's session model makes lifecycle ownership visible to users.
2. Provider integrations need lifecycle, capabilities, metrics, and conformance
   tests, not only one streaming method.
3. Pipecat's explicit frame/pipeline/transport vocabulary scales better than
   mixing orchestration into one provider package.
4. Vocode's five-piece explanation is a useful README test: a new user should
   understand construction without reading internal modules.
5. Examples, contribution rules, security boundaries, and a protocol/API
   compatibility policy are part of the product surface.

Official references used for these decisions:

- [LiveKit Agents overview](https://docs.livekit.io/agents/)
- [LiveKit metrics reference](https://docs.livekit.io/agents/ops/logging/)
- [LiveKit turn detector](https://docs.livekit.io/agents/build/turns/turn-detector/)
- [Pipecat repository](https://github.com/pipecat-ai/pipecat)
- [Vocode architecture](https://docs.vocode.dev/open-source/how-it-works)
- [TEN Framework repository](https://github.com/TEN-framework/ten-framework)

## Immediate iteration order

1. Complete typed outbound browser events and freeze protocol compatibility.
2. Add manifest/provenance around the new shared-core replay runner.
3. Build and label the replay corpus before further threshold tuning.
4. Add provider conformance fixtures for claimed lifecycle capabilities.
5. Add semantic turn completion behind a replaceable interface.
6. Test false interruption recovery and backchannels before adding more providers.
