# Changelog

All notable changes to `open-voice-agent` are documented in this file.

## [Unreleased]

## [2.0.0] - 2026-12-27

Clean-slate minimal streaming rewrite reducing the repository to a focused, low-latency voice pipeline (`Silero VAD -> Streaming ASR -> Streaming LLM -> Streaming TTS`) with zero framework bloat.

### Added

- **Minimal 12-File Streaming Core (`src/open_voice_agent/`)**: Single-source `VoiceConfig`, Silero ONNX + energy fallback `SileroVAD`, streaming WS `StreamingASR`, OpenAI-compatible SSE `StreamingLLM` with clause-level `SentenceChunker`, pre-warmed WS `StreamingTTS` with `Pcm16Aligner`, monotonic `turn_id` `VoiceSession`, `aiohttp` server (`ova`), and zero-build web UI.
- **Pop-Free Continuous `AudioWorklet` Playback (`web/app.js`)**: Continuous ring-buffer `PcmStreamPlayer` with 70 ms jitter prefill, 6 ms fade-in/out, soft limiter, throttled level telemetry, and phase-preserving `Pcm16Downsampler`.
- **Full-Stack Hardening**: Multi-frame barge-in detection across active turns, `< min_speech_ms` `speech_abort` cleanup, WS reconnect turn-state reset, stale pre-warmed TTS socket transparent retry, graceful server shutdown cleanup, and `Cache-Control: no-store` static serving.

### Changed

- **Repository Hygiene**: Removed legacy v0.5 companion/docs/scripts leftovers; aligned `pyproject.toml`, GitHub Actions CI/PyPI workflows, `Dockerfile`, `docker-compose.yml`, `CONTRIBUTING.md`, `README.md`, and `README.zh-CN.md` to v2.0.0.

## [0.4.0] - 2026-12-24

Spatial Voice Stage UI redesign, 1,991× static-asset hot-path caching, transport/runtime/ESM modularization, and production VAD & barge-in upgrades.

### Added

- **Spatial Voice Stage UI (`ova browser`)**: Full-bleed dark spatial stage with animated 3-frame Companion portrait (`companion-idle/talk/blink.webp`, 91.6 KB total) + champagne-gold audio ring, Assistant glacier-blue fluid orb (`stage-engine.js`), floating cinematic subtitles, circular 3-button dock, and collapsible Developer Lab drawer.
- **ETag / `304 Not Modified` Static Asset Caching**: Cached SHA-256 ETags and `@lru_cache` asset loaders in `transport/browser_security.py` (**1,991×** faster warm path, `131.87 µs → 0.066 µs`), plus `tests/unit/test_browser_assets.py` enforcing zero-`innerHTML` and JS syntax guardrails.
- **Silero ONNX Session Cache & Preload (`vad/silero.py`)**: Thread-safe process-level `_SESSION_CACHE`, `preload_silero_session()`, `clear_silero_session_cache()`, and `use_session_cache: bool = True` to eliminate repeated ONNX cold-start across concurrent sessions while keeping per-instance LSTM state isolated.
- **Dynamic Silence Endpointing (`DynamicSilenceConfig`)**: Optional piecewise-linear speech-duration silence window (`enable_grow` / `enable_shrink`, `[min_silence_ms, max_silence_ms]` clamp, 32 ms frame-grid quantization) integrated into `AdaptiveVadPolicy`.
- **Non-Interruptible Turn Protection (`AgentSession`)**: Turn-level `interruptible: bool = True` and `queue_if_protected: bool = False` on `start_turn(...)`, bounded deferred transcript queue (`maxlen=16`) auto-dispatched upon turn completion, and `force: bool = False` on `interrupt(...)`.

### Changed

- **Backend & Frontend Modularization**: Extracted slotted `BrowserWsSession` (`transport/browser_ws.py`, cutting `transport/browser.py` by 56%); decomposed `AgentSession._run` into focused helpers; split `browser/app.js` (**1,497 → 847 lines, -43.4%**) into native browser ES modules (`server-handlers.js`, `audio-capture.js`, `audio-player.js`, `vision-client.js`, `stage-engine.js`) with zero build step; compacted `styles.css` (**3,237 → 1,304 lines, -59.7%**).

### Added

- **「小O (Xiao O)」 Companion Identity, Animated Mascot & Warm Greetings**: Added handcrafted vector mascot (`docs/assets/xiao-o-mascot.svg`), live animated SVG avatar inside `ova browser` (blinks, breathes, shifts emerald/amber/signal-orange by voice state), renamed default persona display label to `小O` (keeping `id="nova"` for 100% API compatibility), added time-of-day greetings, distinct `farewell` lines across all 8 personas, and natural micro-copy on barge-in, screen share, and target highlight.
- **Mic-Free Text Turn & Quick Starter Chips (`text_turn`)**: Type or click one-tap prompts (`介绍你自己`, `看屏查报错`, `圈出开始按钮`) directly in `ova browser` without needing a microphone; auto-connects the WS session and streams full LLM + TTS + latency telemetry.
- **In-Browser Visual Highlight Ring (`screen_highlight`) & Live Detail Toggle (`set_vision_detail`)**: When using an `OpenAICompatibleLlm` in the browser console, `highlight_screen_element` automatically renders a glowing target ring directly over the screen-share preview thumbnail (`#visionHighlightRing`), and users can toggle `low` / `high` vision detail live.
- **Warm-Daemon `--loop` Mode (`companions/macos-overlay/point_cli.py`)**: Keeps the native `ova-overlay` daemon alive across repeated queries.
- **Leak-Free Async Context Managers**: Added `__aenter__` / `__aexit__` to `OpenAICompatibleLlm` and `WebSocketStreamingTTSProvider` to ensure zero `Unclosed client session` warnings.

## [0.3.0] - 2026-12-23

Real-time screen vision, Skydive-style L1 macOS floating guide overlay, hybrid RAG, simultaneous interpretation, 8 scenario agents, 3 switchable UIs, Docker/PyPI OIDC, and **236×–344× faster** warm local KB/memory hot paths.

### Added

- **macOS L1 Floating Guide Companion (`companions/macos-overlay`)**: Zero-dependency Swift 6 / AppKit click-through overlay daemon (`OvaOverlay.swift`, 123 KB binary, pulsing ring + frosted label pill, no Accessibility permission needed), `point_cli.py` live VLM runner, and `build_screen_point_tool()` for in-conversation visual guidance.
- **Real-Time Screen Vision (`LatestFrameBuffer`, `VisionFrame`, `ScreenPoint`)**: Opt-in browser `getDisplayMedia` screen sharing (`1280px / q=0.82` JPEG, 1 fps active / 0.33 fps idle, 16×16 luma diff dedup), in-memory-only sliding window (`video_frame` / `clear_vision` WS v1 controls), `parse_point_2d()` GUI grounding helper, and multimodal `image_url` attachment on `OpenAICompatibleLlm` (verified `457.3 ms` first-audio Vision → CosyVoice3 TTS and 4/4 4K `point_2d` button hits on `Qwen3.5-4B-FP8`).
- **Hybrid RAG Retrieval (`HybridKnowledgeRetriever`)**: Zero-core-dependency `EmbeddingProvider` protocol, unit-normalized dense vectors, and vector-biased linear fusion (`0.85 vector + 0.15 lexical`) over `SqliteKnowledgeBase` / `HttpKnowledgeRetriever`.
- **Simultaneous Interpretation & Pre-Translation (#7, #10)**: `IncrementalSentenceSegmenter`, `SimultaneousTranslator` (LRU cache, rolling context, glossary, numeric fidelity guardrails, 140ms debounced pre-translation), browser spoken TTS integration, and `ova interpret`.
- **8 Scenario Agents, 3 UI Versions & SmartTurn Default (#8, #10)**: Added `interpreter`, `concierge`, and `briefing` personas with `default_mode`/`vad_profile`/`hotwords`; `?ui=studio|minimal|broadcast` themes (including warm cream `minimal` companion and dark `broadcast` desk); multi-turn `P50/P95` and `outputLatency` telemetry; `evaluation/accuracy_bench.py` (`CER`/`WER`/`numeric_exact_match_rate`/`evaluate_eot_suite`).
- **Memory Provenance/TTL, Native Tools, CLI & Skill (#9)**: `MemoryFact` provenance/confidence/TTL with non-destructive SQLite migration, `build_memory_tools()`, incremental `mtime` KB indexing, `ova kb` / `ova memory`, `skills/open-voice-agent/SKILL.md`, `examples/screen_vision_guide.py`, and `docs/knowledge-and-memory.md`.
- **Deployment, PyPI OIDC & Privacy Gate (#9, #10)**: `Dockerfile`, `docker-compose.yml`, `scripts/deploy_smoke.py`, `scripts/bench_hotpath.py`, `.github/workflows/publish-pypi.yml`, and `scripts/audit_privacy.py` wired into CI.
- **Real-Time Streaming Stack (#5, #6)**: `WebSocketStreamingAsrProvider`, dual-protocol sherpa server example, pooled `OpenAICompatibleLlm`, MCP HTTP bridge, tool filler/timeout/cancellation, and browser tool-call cards.

### Performance & Cleanup

- **Warm local KB & memory retrieval**: Added bounded LRU query caches, SQLite `WAL`/`NORMAL`/`MEMORY` pragmas for file-backed DBs, pre-tokenized memory snapshots (with live TTL checks), and pre-normalized hybrid vectors — `kb_fts5_search_us` dropped **`378.1 → 1.1 µs` (`344×`)** and `memory_recall_us` dropped **`188.8 → 0.8 µs` (`236×`)** on `scripts/bench_hotpath.py`.
- Deduplicated `SqliteKnowledgeBase.as_tool()` onto `build_knowledge_tools()`.

### Fixed

- Fixed Python 3.10 `asyncio.TimeoutError` handling in `asr/websocket.py` (#5) and `runtime/agent_session.py` (#6).
- Scrubbed personal machine paths/hostnames from tracked docs and examples (#9) and fixed `[hidden]` translation caption row CSS (#10).

## [0.2.0] - 2026-12-22

First full-stack milestone release of the zero-core-dependency, provider-neutral
Python realtime voice agent runtime.

### Highlights

- **Zero-Core-Dependency MIT Runtime (`dependencies = []`)**: Pure-Python async
  core (`AgentSession`, `RoundController`, `PlaybackLedger`, `TurnDecisionEngine`)
  with clean wheel/sdist build and zero-dependency import gate across Python 3.10–3.13.
- **Playout-Truth Barge-in & History Reconciliation**: Separately accounts for
  generated, sent, and browser-acknowledged-played audio (`PlaybackLedger`).
  Interrupted turns reconcile conversation history strictly from what the user
  actually heard (`100.0%` reconciliation, `0` stale events).
- **Default-On Smart Turn (`SmartTurnEngine`)**: `LinguisticEotPredictor` plus
  lazy optional `OnnxEotPredictor` (`smart-turn` extra) and `TurnPilotBridgeAdapter`
  distinguishing backchannels (`0.0%` false interrupts), echo (`0.0%` false
  interrupts), thinking pauses, and deliberate barge-in.
- **Streaming LLM Function Calling**: `ToolCallingLLMProvider`, `ToolDefinition`,
  `ToolCall`, `ToolResult`, and mid-tool barge-in cancellation with `0` stale
  events and `TurnPolicy.max_response_chars` spoken brevity guardrails.
- **Dual-Stream WebSocket TTS (`<800 ms` Real E2E)**: Zero-core-dep
  `WebSocketStreamingTTSProvider` (`cosyvoice`, `json-pcm`, `cartesia`, `elevenlabs`)
  wired through `BrowserServerConfig`, `ova browser`, `ova tts validate --provider streaming`,
  and `ova bench --tts-url`. Verified on live Ollama (`qwen3:4b-instruct`) + L20
  `Fun-CosyVoice3-0.5B` streaming gateway at **692.0 ms P50 first-audio** (`-56.0%`
  vs Kokoro CPU `1,574.2 ms` baseline) and **0.82 ms P50 cancel latency**.
- **Native S2S Adapter (`WebSocketRealtimeSpeechProvider`)**: Zero-core-dep
  bidirectional WebSocket adapter for **OpenAI Realtime** and **Gemini Live**
  sharing the same `RealtimeSpeechProvider` session boundary (`98.2%` branch coverage).
- **Neutral 4-Way & `+800ms` Barge-in Benchmarks (`ova bench`)**: Added
  `--suite barge-in-800ms` (event-triggered `DynamicBargeIn.after_played_ms`)
  and `--four-way` comparing `local-zero-cost`, `overseas-cascaded`, `cn-cloud`,
  and `native-s2s` profiles reproducibly from the CLI.
- **Studio & Developer Lab Visuals**: 5 hot-swappable real personas (`Nova`,
  `林工`, `Alex`, `苏总监`, `小安`), live 5-stage latency waterfall, Playout Truth
  telemetry, and updated bilingual (`README.md` / `README.zh-CN.md`) architecture
  and latency diagrams.

### Verification

- GitHub Actions CI (`Python 3.10–3.13`): `360 passed, 10 skipped, 0 failed`,
  `90.60%` branch coverage (`>= 90.0%` gate), `uv lock --check`, `ruff`, `mypy`
  (69 files), `scripts/check_docs.py` (30 files), and zero-dep wheel import check.
