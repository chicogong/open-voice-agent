# Changelog

All notable changes to `open-voice-agent` are documented in this file.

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
