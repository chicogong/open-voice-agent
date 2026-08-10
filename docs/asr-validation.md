# Streaming ASR Validation

## Selection

The first real adapter uses [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
with [X-ASR](https://github.com/Gilgamesh-J/X-ASR). Both repositories declare
Apache-2.0 licenses. The selected model is a Chinese/English Zipformer
transducer with punctuation, int8 encoder/joiner, and a 160ms streaming chunk.

This combination was selected for the first adapter because it exposes true
incremental stream state, ships an Apple Silicon wheel, supports Chinese and
English code switching, and avoids a Torch runtime. FunASR remains a strong
later comparison provider; faster-whisper is better treated as a segmented or
final-pass provider rather than the initial partial-transcript baseline.

## Pinned artifacts

- model: `sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05`;
- compressed archive: approximately 134MB;
- extracted cache: approximately 175MiB on disk;
- archive SHA-256: `8a6fca056e1a342546edd78be4d50274e2c01898e7b8ae8fc336f6410319c399`;
- encoder SHA-256: `68633dced8b8891be5b9309496cd939bbeba9188f1c1774957196f11a491aa25`;
- decoder SHA-256: `a1cbc9eac2d5e3fb6617a218c67ad6daaa7f4e0fd225f08b2c22ab0413c8c257`;
- joiner SHA-256: `aedb7fa697b2ab43f20499826fff7c997eea7d67db77be97769aeeeb726e63b3`;
- tokens SHA-256: `b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c`;
- BPE SHA-256: `f87a38025a5fdd1e4e9591f6a44bb81295097ce0b80df6f4ab9f44e52c64ca5f`.

The downloader verifies the archive before extraction, extracts only the five
required files, verifies each extracted file, and atomically publishes the
directory. Models are cached outside the repository.

## Apple Silicon packaging finding

On macOS arm64, `sherpa-onnx==1.13.4` dynamically loads
`libonnxruntime.1.27.0.dylib`. The wheel dependency metadata did not retain
`sherpa-onnx-core` during `uv sync`, even though a direct install pulled it in.
The `asr` extra therefore declares the matching native core explicitly on
Darwin. A clean-environment test must remain in the release gate.

## Measured results

Observed on 2026-08-10 using an Apple M3 Pro, two decoder threads, greedy
search, and canonical 16kHz frames:

| Scenario | Duration | Partials | Final | Decode RTF |
|---|---:|---:|---|---:|
| Bundled X-ASR Chinese/English sample | 5.10s | 11 | `这是第一种， 第二种叫呃与 always always` | 0.0740 |
| macOS Mandarin synthetic control | 6.372s | 17–18 | `你好， 这是开放语音助手的刘氏语音识别测试` | 0.0824–0.0838 |

The Mandarin reference said `流式` while the model emitted `刘氏`: two
character substitutions across 19 normalized reference characters, or 10.53%
CER on this single synthetic control. This is recorded as a quality failure,
not hidden by punctuation normalization.

Model initialization took approximately 774ms and the process reached roughly
460MiB maximum RSS. Four model-provided samples decoded at RTF 0.083–0.090 in a
separate direct-stream run.

## Browser result

Chromium fake-microphone E2E passed for both the official English control and
the Mandarin synthetic control. The test exercises `getUserMedia`,
AudioWorklet, 44.1kHz browser output, server resampling, Silero start/end,
pre-roll, X-ASR partials, VAD-triggered finalization, rendered final text,
stop/flush, mobile layout, and browser error collection.

## Interpretation and next quality work

This proves runtime integration, incremental revisions, finalization,
performance headroom, packaging, and offline browser delivery. It does not
establish production CER/WER. The X-ASR technical report is still marked as
forthcoming upstream, and its README describes a mix of open-source and
collected training data without a complete corpus manifest.

Before choosing this model as the production default:

1. record a consented, locally retained Mandarin/English device corpus;
2. measure normalized CER/WER by device, distance, noise, accent, and code switch;
3. compare X-ASR 160/480ms, FunASR streaming Paraformer, and a final-pass model;
4. evaluate hotwords for project names without masking general regressions;
5. measure concurrent stream memory, first-partial latency, and long-session drift.
