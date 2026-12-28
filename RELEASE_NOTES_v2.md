# Open Voice Agent v2.0.0 — Release & PR Notes

**Branch**: `feat/v2-clean-streaming-rewrite` (base: `main` @ `128b3ee`, net diff: `-36,837` lines across 14 lean Python modules + 3 zero-framework frontend files)

## What's New in v2.0.0

### 1. Adaptive Multi-Mode Hardware Engine
- Automatic CPU / RAM / GPU profiling (`lite` / `standard` / `pro` tiers) with zero extra dependencies (`hardware.py`), plus `python -m open_voice_agent --doctor` diagnostics.
- Six runtime modes (`auto`, `remote`, `local-onnx`, `local-lite`, `local-mlx`, `hybrid`) with live hot-switching via `/api/config` and automatic Ollama routing (`11434/v1`) for `local-*` modes.
- True offline local backends (`backends.py`): thread-safe Sherpa-ONNX `x-asr` streaming transducer ASR (0.6s right-context silence tail), Kokoro-82M int8 24 kHz TTS, and zero-download `macOS Say` fallback.

### 2. Built-in Voice Assistant Toolbox & TaskId / RoundId Telemetry
- Voice-invoked local tools (`tools.py`): `get_current_time`, `calculate` (AST-sandboxed, rejects bools/oversized powers), `save_note` (newline-sanitized), `list_notes`, `set_timer`, and `system_status`.
- Line-buffered JSONL telemetry (`telemetry.py`) with `TaskId` / `RoundId` tracking (`~/.open-voice-agent/logs/latest.jsonl` via atomic symlink), per-line corruption recovery, and missing-metadata `task_id` self-healing.

### 3. Fluid Zero-Bundler Web Studio & AI Admin Console (`⌘K`)
- 60/120fps Canvas 2D fluid waveform visualizer with state-reactive ambient aurora (`web/index.html`, `web/style.css`, `web/app.js`).
- Zero-GC `AudioWorklet` DSP: 3-tap anti-alias 48 kHz -> 16 kHz mic capture, DC blocker, smooth streaming AGC, ±48-sample cross-correlation WSOLA speed control (`1.0x–1.35x`), full WSOLA/filter state reset on barge-in, and 4-byte `uint32` `turn_id` binary framing to eliminate dirty frames.
- Slide-over Admin Console (`⌘K`) with AI one-click parameter optimizer, atomic config persistence (`~/.open-voice-agent/config.json` auto-reloaded on startup), live hardware topology, and round-level latency logs.

### 4. Hardening Highlights (130+ Review Passes)
- Fixed duplicate assistant message bubbles and `.msg-meta` latency badge loss on `assistant_done`.
- Added 250ms echo-convergence `barge_in_grace_ms`, expanded ZH/EN semantic EOU continuation cues, persona-switch turn interruption, and `_closed` timer guards.
- Hardened `StreamingAsr` reconnect locking, Ollama streaming `dict`-typed `tool_calls` arguments, `StreamingTts` malformed base64 tolerance, and full frontend `esc()` XSS escaping + exponential WS reconnect backoff.

## Verified Benchmarks (Apple M3 Pro · 36 GB RAM)

| Component | Metric | Measured Result |
| --- | --- | --- |
| Base Server Startup (`--doctor`) | Process RSS | `48.4–48.5 MB` |
| Silero VAD ONNX (zero-alloc) | 500 frames (16s audio) | `45.7 ms` (`91.4 µs/frame`, `350.2x` RT) |
| `SessionTelemetry` JSONL | 1,000 events | `6.0 ms` (`6.0 µs/event`) |
| AudioWorklet WSOLA (±48 xcorr) | 15s @ 48 kHz | `109.8 ms` (`136.7x` RT, `0` NaNs) |
| Local `x-asr` + `Kokoro` int8 | Offline closed-loop | `2.5x` RT ASR / `1.5x` RT TTS (`839.8 MB` combined RSS) |

## Verification & CI Gates

All 6 local quality gates pass on `feat/v2-clean-streaming-rewrite`:
- `ruff check src tests scripts examples` — `All checks passed!`
- `mypy src/open_voice_agent` — `Success: no issues found in 14 source files`
- `scripts/check_docs.py` — `Markdown links OK`
- `scripts/audit_privacy.py` — `Privacy audit passed` (zero personal paths, hostnames, private IPs, or tokens)
- `node --check src/open_voice_agent/web/app.js` — clean
- `pytest --cov=open_voice_agent -q tests` — **37 passed**, **82% total coverage** (`config.py` 96%, `tools.py` 91%, `vad.py` 90%, `session.py` 87%, `tts.py` 87%, `server.py` 86%, `telemetry.py` 86%)
