# Open Voice Agent v2

[English](README.md) | [中文](README.zh-CN.md)

Adaptive, low-latency, multi-mode streaming voice assistant studio that runs in one command on any laptop or workstation:

`Mic (16 kHz PCM) -> Silero VAD (ONNX) -> ASR (Local ONNX / Remote WS) -> LLM + Local Tools (Ollama / OpenAI-compat SSE) -> Eager Clause Chunker -> TTS (Kokoro ONNX / macOS Say / Remote WS) -> Continuous AudioWorklet Player (WSOLA)`

## Highlights

- **Multi-Mode Hardware Adaptation**: Automatically profiles CPU/RAM/GPU (`lite` / `standard` / `pro`) and selects the optimal stack across `auto`, `remote`, `local-onnx`, `local-lite`, `local-mlx`, and `hybrid`.
- **True Offline Local Backends**: Built-in Sherpa-ONNX `x-asr` streaming transducer ASR, Kokoro-82M int8 24 kHz TTS, zero-download `macOS Say` fallback, and automatic local Ollama routing (`11434/v1`).
- **Built-in Assistant Toolbox**: Voice-invoked local tools (`get_current_time`, `calculate`, `save_note`, `list_notes`, `set_timer`, `system_status`) with AST sandboxing and safe argument clamping.
- **TaskId / RoundId / TextIdx Structured Telemetry**: Zero-overhead line-buffered JSONL logging (`~/.open-voice-agent/logs/latest.jsonl` via atomic symlink) tracking four-stage turn timing (`first_sentence_ms`, `tn_first_ms`, `first_audio_ms`, `playback_start_ms`) alongside `asr_ms`, `llm_ttft_ms`, `tts_ttfa_ms`, `e2e_ttfa_ms`, and `rss_mb`.
- **Fluid Web Studio & Admin Console (`⌘K`)**: Zero-bundler 60/120fps Canvas 2D waveform visualizer, AudioWorklet WSOLA cross-correlation speed control (`1.0x–1.35x`), 4-byte `turn_id` zero-dirty-frame barge-in, and AI one-click parameter optimizer.

## Requirements & Installation

- **Python**: `>= 3.11` (see `pyproject.toml`).
- **Version Note**: The source tree on `main` is **`v2.0.0`**; the latest published PyPI/GitHub Release package is still `0.4.0`. To run v2 features (offline `local-onnx` / `local-lite`, Admin Console, `TextIdx` telemetry), install directly from source:

```bash
# Install v2.0.0 from source (adds the `ova` CLI entrypoint)
pip install -e .

# Optional: install local ONNX speech runtime for `local-onnx` mode
pip install sherpa-onnx onnxruntime

# Download offline Silero VAD + x-asr + Kokoro int8 models into `.models/`
python scripts/download_models.py
```

## Quickstart

```bash
# 1. Inspect hardware, detected runtimes, and recommended mode
PYTHONPATH=src python -m open_voice_agent --doctor

# 2. Launch with automatic hardware & service adaptation (or run `ova --port 8766 --mode auto`)
PYTHONPATH=src python -m open_voice_agent --port 8766 --mode auto
```

Open `127.0.0.1:8766` in your browser, press `Space` to start talking, `Esc` to barge-in, or `⌘K` / `Ctrl+K` to open the Admin Console & AI Optimizer.

### Environment Variables

- `OVA_MODE` (`auto` | `remote` | `local-onnx` | `local-lite` | `local-mlx` | `hybrid`)
- `OVA_MODELS_DIR` (path containing `silero_vad.onnx`, `x-asr/`, `kokoro/`)
- `OVA_OLLAMA_BASE_URL` / `OVA_OLLAMA_MODEL` (for `local-*` modes)
- `OVA_ASR_URL` / `OVA_LLM_BASE_URL` / `OVA_LLM_MODEL` / `OVA_LLM_API_KEY` / `OVA_TTS_URL`
- `OVA_TTS_VOICE` / `OVA_TTS_CLAUSE_QUEUE_SIZE` (default `16`) / `OVA_PLAYBACK_SPEED` / `OVA_SILENCE_MS` / `OVA_VAD_THRESHOLD` / `OVA_BARGE_IN_FRAMES`

Saved defaults from the Admin Console (`~/.open-voice-agent/config.json`) are loaded automatically on startup and overridden by explicit `OVA_*` variables.

## Architecture

Lean Python modules + 3 zero-framework frontend files (`web/index.html`, `web/style.css`, `web/app.js`):

- `config.py`: Single `VoiceConfig` dataclass with `~/.open-voice-agent/config.json` persistence and `OVA_*` environment variable overrides (including `tts_clause_queue_size=16` and `svad_veto_wait_ms=200`).
- `hardware.py`: Zero-dependency Apple Silicon / NVIDIA / CPU profiler, tier classifier, async port probing, and RSS monitor.
- `backends.py`: Thread-safe `LocalSherpaAsr`, `LocalKokoroTts`, `MacOsSayTts`, and mode-aware `build_*_backend` factories.
- `vad.py`: Zero-allocation Silero VAD ONNX v5 (`91.4 µs/frame`, `350x` real-time).
- `asr.py` / `llm.py` / `tts.py`: Persistent streaming WS/SSE clients with reconnect locks, parallel ASR context hints, dual-window `SentenceChunker` with Markdown state machine, Ollama tool-call compatibility, and `Pcm16Aligner`.
- `session.py`: `VoiceSession` state machine with dynamic silence hold, echo-convergence barge-in grace, optional async SVAD veto (disabled by default), hot mode switching, and `turn_id` binary framing.
- `tools.py` / `optimizer.py` / `telemetry.py`: Sandboxed local toolbox, telemetry-driven AI config optimizer, and atomic JSONL session logger.
- `server.py`: `aiohttp` HTTP + `/ws` + Admin REST APIs (`/health`, `/api/hardware`, `/api/config`, `/api/ai-optimize`, `/api/logs/latest`).

For deep dives on v2 architecture upgrades, benchmarks, and relay boundaries, see:
- [docs/voice-architecture-upgrades.md](docs/voice-architecture-upgrades.md)
- [docs/streaming-telemetry-and-relay-boundary.md](docs/streaming-telemetry-and-relay-boundary.md)

## Verified Benchmarks (Apple M3 Pro · 36 GB RAM)

| Component | Metric | Measured Result |
| --- | --- | --- |
| Base Server Startup (`--doctor`) | Process RSS | `48.4 MB` |
| Silero VAD ONNX (zero-alloc) | 500 frames (16s audio) | `45.7 ms` (`91.4 µs/frame`, `350.2x` RT) |
| `SessionTelemetry` JSONL | 1,000 events | `6.0 ms` (`6.0 µs/event`) |
| AudioWorklet WSOLA (±48 xcorr) | 15s @ 48 kHz | `109.8 ms` (`136.7x` RT, `0` NaNs) |
| Local `x-asr` + `Kokoro` int8 | Offline closed-loop | `2.5x` RT ASR / `1.5x` RT TTS (`840 MB` combined RSS) |

## Verification

```bash
PYTHONPATH=src pytest --cov=open_voice_agent -v tests
ruff check src tests scripts examples
mypy src/open_voice_agent
python scripts/check_docs.py
python scripts/audit_privacy.py
node --check src/open_voice_agent/web/app.js
```
