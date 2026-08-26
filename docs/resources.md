# Provider Candidates

## Reusable with license verification

| Resource | Intended use |
|---|---|
| FunASR | optional Apache-2.0 local ASR provider or sidecar |
| Silero VAD v6.2.1 | MIT-licensed ONNX model pinned by URL and SHA-256; optional CPU adapter |
| python-soxr / libsoxr | optional LGPL-2.1+ streaming sample-rate conversion used by the `vad` extra |
| sherpa-onnx 1.13.x | Apache-2.0 true-streaming ASR runtime; macOS also pins its native core wheel explicitly |
| X-ASR zh/en 160ms int8 | Apache-2.0 Chinese/English Zipformer transducer, pinned archive and file checksums |
| Ollama 0.32.x | MIT-licensed local HTTP runner with NDJSON streaming and client-close cancellation |
| Qwen3 4B Instruct | Apache-2.0 local Chinese/English non-reasoning LLM; current low-latency default |
| Kokoro multi-lang v1.1 int8 | Apache-2.0 local Chinese/English TTS, 103 speakers, 24kHz callback streaming |
| ffvoice-engine 0.8.3 | MIT-licensed optional Whisper backend; integrated as final-only buffered ASR |
| ffvoice-engine v0.9 development build | Optional live ASR with partials, bounded inference, and cooperative Whisper cancellation; local integration only until a compatible artifact is published |
| flow-tts 0.1.x | MIT-licensed optional Tencent Cloud client; integrated as buffered PCM TTS, credentials supplied by the caller |

Candidates are evaluated on streaming support, cancellation semantics, latency,
quality, deployment model, cost, and license compatibility before integration.

Implemented behavior is recorded in the typed
[provider capability matrix](providers.md); this candidate list alone is not a
claim that an adapter exists or conforms.

Optional dependencies retain their own licenses; installing the `vad` extra
does not relicense those packages under this repository's MIT license.
