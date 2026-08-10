# Provider Candidates

## Reusable with license verification

| Resource | Intended use |
|---|---|
| FunASR | optional Apache-2.0 local ASR provider or sidecar |
| Silero VAD v6.2.1 | MIT-licensed ONNX model pinned by URL and SHA-256; optional CPU adapter |
| python-soxr / libsoxr | optional LGPL-2.1+ streaming sample-rate conversion used by the `vad` extra |
| sherpa-onnx 1.13.x | Apache-2.0 true-streaming ASR runtime; macOS also pins its native core wheel explicitly |
| X-ASR zh/en 160ms int8 | Apache-2.0 Chinese/English Zipformer transducer, pinned archive and file checksums |

Candidates are evaluated on streaming support, cancellation semantics, latency,
quality, deployment model, cost, and license compatibility before integration.

Optional dependencies retain their own licenses; installing the `vad` extra
does not relicense those packages under this repository's MIT license.
