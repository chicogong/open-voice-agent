# Apple Silicon (M3 Pro 36 GB) Pure-Local Offline Voice Stack Guide

This guide documents the research, runtime verification, and measured M3 Pro (36 GB Unified Memory) benchmarks behind Open Voice Agent v2's `--profile local` offline stack, clearly separating **locally measured** metrics from **cited upstream specs**.

> **Quickstart**: Run `PYTHONPATH=src python3 -m open_voice_agent --profile local --doctor` to inspect detected runtimes, or `PYTHONPATH=src python3 -m open_voice_agent --profile local` to launch the local web voice studio (`127.0.0.1:8766`) without touching any cloud endpoint.

## 1. Local Pipeline Architecture (`--profile local`)

```mermaid
flowchart LR
    MIC["16 kHz PCM16 Input"] --> VAD["Silero VAD v5/v6 ONNX<br/>576-sample window · 0.088 ms/frame"]
    VAD -->|"speech_start..speech_end"| ASR["LocalSherpaAsr (x-asr int8)<br/>64.9-76.6 ms final · 0.088 RTF"]
    VAD -->|"barge_in_frames=2"| BI["Instant Barge-In<br/>213.6 ms abort (local-mlx)"]
    ASR --> LLM["Local Ollama (qwen3:4b-instruct)<br/>133-219 ms warm TTFT"]
    LLM -->|"dual-track SentenceChunker"| TTS{"--profile local TTS"}
    TTS -->|"Apple Silicon + mlx-audio"| MLX["LocalMlxTts (Qwen3-TTS-0.6B-4bit)<br/>125-126 ms chunk · 410 ms E2E TTS TTFA"]
    TTS -->|"ONNX fallback"| KOK["LocalKokoroTts (Kokoro-82M int8)<br/>1,276 ms 6c · 1,788 ms E2E TTS TTFA"]
    TTS -->|"Zero-download fallback"| SAY["MacOsSayTts (macOS say)<br/>961 ms 6c · 27 MiB child RSS"]
    MLX --> OUT["24 kHz PCM16 + 4-byte turn_id"]
    KOK --> OUT
    SAY --> OUT
```

### Runtime Capability Snapshot (Verified on Target Environment)

- **Hardware**: Apple M3 Pro, 36.0 GB Unified Memory, 12 CPU cores, macOS Darwin `arm64`, Python `3.12.9`.
- **`mlx-audio` (`0.6.13`)**: Includes `qwen3_tts`, `voxcpm2`, `omnivoice`, `kokoro`, `qwen3_asr`, `parakeet`, and `fireredasr2` (`cosyvoice3` MLX weights/runner require `mlx-audio-plus`).
- **`sherpa-onnx` (`2.0.4`)**: `VadModelConfig` exposes `silero_vad` and `ten_vad` (does **not** bundle `FireRedVAD`, which uses its own standalone DFSMN/ONNX/NCNN runtime).
- **Local Assets**: `.models/` (`silero_vad.onnx`, `x-asr/`, `kokoro/`), Ollama (`qwen3:4b-instruct`, `qwen3.5:9b`), Hugging Face cache (`mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit`).

---

## 2. Stage-by-Stage Technology Comparison

### 2.1 VAD & End-of-Turn Detection

| Component | Runtime / Size | Frame / Accuracy Metrics | Pros & Trade-offs | Selection |
| --- | --- | --- | --- | --- |
| **Silero VAD (v5/v6 ONNX)** | `onnxruntime` CPU (`~2.2 MB`) | **Measured**: `0.088 ms/frame` (`343.6× RT`, `88.3 MiB` RSS). **Cited** (FLEURS-VAD-102): `95.95% F1`, `9.41% FAR`, `3.95% MR` | Zero-alloc 576-sample v5 window in [vad.py](../src/open_voice_agent/vad.py); rock-solid stability | **Default (`--profile local`)** |
| **TEN-VAD** | `sherpa-onnx 2.0.4` (`VadModelConfig.ten_vad`) | **Cited** (FLEURS-VAD-102): `95.19% F1`, `15.47% FAR`, `2.95% MR`, 16 ms hop | Low miss rate and crisp 16 ms frame hop, but higher false alarm rate in noise | Optional `sherpa-onnx` alternative |
| **FireRedVAD** | Standalone DFSMN (`~0.6M` params, ONNX/NCNN) | **Cited** (FLEURS-VAD-102): `97.57% F1`, `99.60% AUC-ROC`, `2.69% FAR`, `3.62% MR` | Lowest false-alarm rate against background noise/music; not built into `sherpa-onnx` | Recommended future noisy-room upgrade |
| **Smart Turn v3 + Semantic EOU** | `8 MB` quantized ONNX (**Cited**) / Rule EOU (**OVA**) | **Cited**: `12-50 ms` CPU turn check (Smart Turn v3); **OVA**: `220/320/500 ms` dynamic pause | OVA adjusts `silence_ms` from partial ASR punctuation (`fast_silence_ms=220` vs `hold_silence_ms=500`) | **OVA semantic EOU** today; Smart Turn v3 next |

### 2.2 Local Streaming ASR

| Component | Runtime / Footprint | Speed / Latency | Multilingual & Noise Profile | Selection |
| --- | --- | --- | --- | --- |
| **`sherpa-onnx x-asr`** (bilingual zipformer int8) | `sherpa-onnx` CPU (`509.3 MiB` cumulative RSS) | **Measured**: `488.4 ms` total on `5.53 s` WAV (`0.0884 RTF`, `11.3× RT`), `46.5 ms` tail finish; **`64.9-76.6 ms`** E2E `asr_ms` | True streaming partials + ZH/EN code-switching; instant finalization | **Default (`local-onnx` & `local-mlx`)** |
| **`Qwen3-ASR` (`0.6B` / `1.7B` MLX)** | `mlx-audio 0.6.13` (`~1.1-1.8 GB` 4/5-bit for `1.7B`) | **Cited**: `~0.1 RTF` (`~10× RT`), autoregressive decoder | Strongest ZH dialect/accent/noise robustness (`~3.8%` clean EN WER); non-streaming chunk latency | Recommended batch / accuracy upgrade |
| **`Parakeet TDT v3` (`0.6B` MLX)** | `mlx-audio` / `parakeet-mlx` (`~0.5-1.2 GB`) | **Cited**: `<0.015 RTF` (`60-73× RT`), native token timestamps | Ultra-fast EN & European languages (`~3-5%` clean WER); lacks native CJK focus | Best for EN-only low-latency mode |
| **`FireRedASR2`** | `mlx-audio 0.6.13` (`stt.models.fireredasr2`) | **Cited**: High-accuracy Mandarin/EN offline/AED pass | Better for offline second-pass correction or pipeline gating than live frame partials | Offline / second-pass |

### 2.3 Local LLM Serving (`Ollama` vs `mlx-lm`)

| Option | Measured Warm Latency (M3 Pro 36 GB) | Memory & Ergonomics | Voice-Agent Fit | Selection |
| --- | --- | --- | --- | --- |
| **Ollama `qwen3:4b-instruct`** | **Measured**: `133.4-219.0 ms` content TTFT, **`179.1-262.1 ms`** first 6-char CJK clause, `463.5-537.2 ms` total (48 tok) | `~2.5-3.5 GB` unified RAM; HTTP/OpenAI SSE on `:11434`; prefix KV cache | Zero thinking-token stall; pairs cleanly with dual-track `SentenceChunker` | **Default (`--profile local`)** |
| **Ollama `qwen3.5:9b` (`think=True` default)** | **Measured**: `495.6 ms` thinking TTFT, **`0` content chars** within 48 tok (`2,679.6 ms`) | `~6-7 GB` unified RAM; reasoning tokens block spoken output unless disabled | Unsuitable for live voice unless `think=False` is passed | Avoid default `think=True` in voice |
| **Ollama `qwen3.5:9b` (`think=False`)** | **Measured**: `364.7 ms` content TTFT, `468.8 ms` first clause, `1,036.3 ms` total | Stronger reasoning quality at ~2× latency cost vs `qwen3:4b-instruct` | Good `--model qwen3.5:9b` option when quality beats speed | Optional quality upgrade |
| **`mlx-lm` (`0.32.2` native MLX)** | **Cited**: `~15-30%` higher token/s throughput and `~10%` lower RAM overhead vs GGUF | Requires dedicated persistent HTTP server (`mlx_lm.server` / `oMLX`) for prefix KV cache | Ideal when consolidating LLM + TTS inside a single Python MLX server | Future unified MLX server option |

### 2.4 Local TTS & End-to-End Full-Duplex Reference Baselines

| Engine / Baseline | Runtime / Memory | First-Audio Latency (TTFA) & RTF | Voice Quality & Ecosystem Notes | Selection |
| --- | --- | --- | --- | --- |
| **`LocalMlxTts` (`Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit`)** | `mlx-audio 0.6.13` (`1,459.4 MiB` bench / `1,718.5 MiB` E2E RSS) | **Measured**: `126.4 ms` (6c ZH, `0.306 RTF`), `124.5 ms` (13c ZH, `0.289 RTF`), `124.5 ms` (EN, `0.290 RTF`); E2E `tts_ttfa = 377.7-409.9 ms` | Streaming chunk emission (`streaming_interval=0.45`), natural bilingual ZH/EN, 9 built-in speakers + cloning support; `4.06 s` one-time startup warm load | **Default Apple Silicon (`local-mlx`)** |
| **`LocalKokoroTts` (`Kokoro-82M int8`)** | `sherpa-onnx` CPU (`798.6 MiB` bench / `916.4 MiB` E2E RSS) | **Measured**: `1,276.3 ms` (6c ZH, `0.738 RTF`), `1,889.2 ms` (13c ZH, `0.629 RTF`), `998.4 ms` (EN, `0.639 RTF`); E2E `tts_ttfa = 1,788.4 ms` | ~800 MiB lighter than MLX and zero GPU contention, but non-streaming clause synth is **10-15× slower** at stage TTFA and **~4.4× slower** E2E | **CPU / Cross-platform (`local-onnx`)** |
| **`MacOsSayTts` (`macOS say`)** | Native OS daemon (`27.2 MiB` child peak RSS) | **Measured**: `961.1 ms` (6c ZH), `987.6 ms` (13c ZH), `1,079.8 ms` (EN) | Zero model download; robotic prosody | **Fallback (`local-lite`)** |
| **`VoxCPM2` (2B MLX)** | `mlx-audio 0.6.13` (`tts.models.voxcpm2`) | **Cited**: 48 kHz latent generation, zero-shot cloning | Higher fidelity/48 kHz output at larger memory cost; supported by `LocalMlxTts` (`--mlx-tts-model`) | High-fidelity cloning option |
| **`CosyVoice3-0.5B` (MLX / PyTorch)** | `mlx-audio-plus` (not in `mlx-audio 0.6.13`) | **Cited**: `~150 ms` bi-streaming TTFA; `~0.5 RTF` on M2 Max, `<0.1 RTF` on RTX 4090 | Strongest Chinese dialect & emotion control; needs `mlx-audio-plus` on Mac or GPU server | Server / `mlx-audio-plus` option |
| **`OmniVoice`** (`k2-fsa/OmniVoice`) | `mlx-audio 0.6.13` / PyTorch | **Cited**: `0.022-0.06 RTF` batched GPU; `0.56 RTF` 8-step CPU | 600+ languages, optimized for batch throughput | Batch / multilingual candidate |
| **`MiniCPM-o 4.5` (9B int4)** | End-to-end Omni S2S (**Cited**: `~11 GB` RAM) | **Cited**: Native full-duplex streaming (`Omni-Flow` shared temporal axis) | Eliminates ASR->LLM->TTS handoffs, but less modular for tool calling/ASR biasing/per-stage debugging | End-to-end duplex reference |
| **OSS Voice Reference Stacks** | `mthomas100/local-voice`, `kwindla/macos-local-voice-agents`, `OpenWhispr`, `Voicebox` | **Cited**: `874 ms` median (`local-voice`), `<800 ms` (`macos-local-voice-agents`) | Pipecat + Smart Turn v3 / Parakeet / Kokoro architectures validate sub-second Apple Silicon cascade | Design & UX benchmarks |

---

## 3. Measured M3 Pro (36 GB) Results

All measurements below were executed offline (microphone disabled, deterministic WAV replay) on **Apple M3 Pro / 36.0 GB RAM / Python 3.12.9**.

### 3.1 Isolated Stage Benchmark (`benchmark_apple_silicon_voice_stack.py`)

| Stage | Backend | Load + Warm (ms) | First Output (ms) | Total (ms) | RTF | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| VAD (`5.53 s` WAV) | `silero-vad-onnx` (v5 576-sample) | 21.48 | 0.088 (`p50/frame`) | 16.10 | 0.00291 | 88.25 |
| ASR (`5.53 s` WAV) | `sherpa-onnx-x-asr (t=4)` | 1,234.85 | 46.46 (`tail`) | 488.40 | 0.0884 | 509.34 |
| TTS (6c ZH) | `kokoro-int8-onnx (t=4)` | 2,076.82 | 1,276.28 | 1,276.28 | 0.7375 | 798.62 |
| TTS (13c ZH) | `kokoro-int8-onnx (t=4)` | 0.00 | 1,889.22 | 1,889.22 | 0.6287 | 798.62 |
| TTS (27c EN) | `kokoro-int8-onnx (t=4)` | 0.00 | 998.40 | 998.40 | 0.6387 | 798.62 |
| TTS (6c ZH) | `macos-say (Tingting)` | 0.00 | 961.10 | 961.10 | 0.8286 | 27.20 (`child`) |
| TTS (6c ZH) | `mlx-audio (Qwen3-TTS-0.6B-4bit)` | 4,055.77 | **126.37** | 514.34 | 0.3062 | 1,459.42 |
| TTS (13c ZH) | `mlx-audio (Qwen3-TTS-0.6B-4bit)` | 0.00 | **124.53** | 878.04 | 0.2888 | 1,459.42 |
| TTS (27c EN) | `mlx-audio (Qwen3-TTS-0.6B-4bit)` | 0.00 | **124.51** | 696.52 | 0.2902 | 1,459.42 |
| LLM (warm chat) | `ollama (qwen3:4b-instruct)` | — | **179.08** (`cjk<=6`, `ttft=133.36`) | 463.54 | — | — |
| LLM (warm chat) | `ollama (qwen3.5:9b, think=False)` | — | 468.80 (`cjk<=6`, `ttft=364.70`) | 1,036.30 | — | — |

### 3.2 Isolated Unmocked Closed-Loop E2E (`verify_local_voice_e2e.py --mode live`)

Each backend was measured in a separate Python subprocess using cached 16 kHz WAV probes (`SileroVAD -> LocalSherpaAsr -> Ollama qwen3:4b-instruct -> TTS`) to prevent `LocalMlxTts` weights from inflating `Kokoro`'s Peak RSS:

| Metric | `local-mlx` (`LocalMlxTts` 0.6B-4bit) | `local-onnx` (`Kokoro-82M int8`) |
| --- | ---: | ---: |
| Startup warmup (`session.start()`) | `3,204.6 ms` | `1,852.4 ms` |
| Turn 1 `asr_ms` | `64.9 ms` | `76.6 ms` |
| Turn 1 `llm_ttft_ms` | `524.7 ms` | `145.6 ms` |
| Turn 1 `first_sentence_ms` | `791.8 ms` | `397.2 ms` |
| Turn 1 `tts_ttfa_ms` | **`409.9 ms`** | `1,788.4 ms` |
| Turn 1 **`e2e_ttfa_ms`** (audio-in -> audio-out) | **`1,201.7 ms`** (`14.08 s` audio) | `2,185.6 ms` (`6.96 s` audio) |
| Turn 2 warm `llm_ttft_ms` / `tts_ttfa_ms` / `e2e_ttfa_ms` | `183.6 ms` / **`377.7 ms`** / **`732.3 ms`** | `339.7 ms` / `1,979.2 ms` / `2,507.1 ms` |
| Turn 2 voice barge-in abort latency | **`213.6 ms`** | `79.5 ms` |
| Isolated OVA process Peak RSS | `1,718.52 MiB` | `916.44 MiB` |
| Total system memory footprint (OVA + Ollama `qwen3:4b-instruct`) | **~4.5–5.5 GB** (budget `< 22 GB`) | **~3.5–4.5 GB** (budget `< 22 GB`) |

---

## 4. Reproducible Commands

```bash
# 1. Inspect hardware & local profile routing (never connects to remote endpoints)
PYTHONPATH=src python3 -m open_voice_agent --profile local --doctor

# 2. Launch OVA in pure-local mode (auto-selects local-mlx on Apple Silicon + mlx-audio,
#    local-onnx when x-asr/kokoro exist, or local-lite otherwise)
ollama serve  # in another terminal, with `ollama pull qwen3:4b-instruct`
PYTHONPATH=src python3 -m open_voice_agent --profile local

# 3. Deterministic CI-safe E2E check (loopback HTTP/WS + Turn 1 + Turn 2 barge-in, <1s)
PYTHONPATH=src python3 scripts/verify_local_voice_e2e.py

# 4. Unmocked M3 Pro live offline E2E benchmark (auto-stops ephemeral ollama serve)
PYTHONPATH=src uv run --no-project --python 3.12 \
  --with mlx-audio --with sherpa-onnx --with onnxruntime --with aiohttp --with soxr --with numpy \
  python3 scripts/verify_local_voice_e2e.py --mode live --tts-backend mlx --ephemeral-ollama

# 5. Stage-level Apple Silicon benchmark (VAD / ASR / Kokoro / Say / MLX / Ollama)
PYTHONPATH=src uv run --no-project --python 3.12 \
  --with mlx-audio --with sherpa-onnx --with onnxruntime --with aiohttp --with soxr --with numpy \
  python3 scripts/benchmark_apple_silicon_voice_stack.py --include-mlx --include-ollama
```

See also: [voice-architecture-upgrades.md](voice-architecture-upgrades.md), [backends.py](../src/open_voice_agent/backends.py), [config.py](../src/open_voice_agent/config.py), [server.py](../src/open_voice_agent/server.py), [verify_local_voice_e2e.py](../scripts/verify_local_voice_e2e.py), and [benchmark_apple_silicon_voice_stack.py](../scripts/benchmark_apple_silicon_voice_stack.py).
