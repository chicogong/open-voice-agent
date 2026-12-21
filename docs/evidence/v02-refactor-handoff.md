# v0.2 Zero-Legacy Refactor — Verification & Real-Stack Handoff

Generated: 2026-12-20  
Repository: `/Users/haorangong/Github/voice/open-voice-agent`  
Branch: `main` (base commit `ce9b352`)

## 1. Completed Scope

### Code (zero backward-compatibility shims)
- Removed legacy shims: `src/open_voice_agent/llm/coordinator.py` (`StreamingTurnCoordinator`), `SessionEmitter` alias in `runtime/agent_session.py`, and `ASRProvider` alias in `runtime/providers.py` / `runtime/__init__.py`.
- Added zero-dependency `BrowserServerConfig` (`src/open_voice_agent/transport/config.py`) replacing 13+ positional arguments in `run_browser` / `run_browser_server`, with `smart_turn=True` by default and `--no-smart-turn` opt-out; added `--demo` alias alongside `--mock` on `ova browser`.
- Made `src/open_voice_agent/transport/__init__.py` lazy-load `browser.py` via PEP 562 `__getattr__` so base imports (`open_voice_agent`, `cli`, `llm`, `BrowserServerConfig`) never load `numpy` or `aiohttp`.
- Updated `src/open_voice_agent/tts/model_store.py` pinned SHA-256 checksums for upstream repacked `kokoro-int8-multi-lang-v1_1.tar.bz2` (`archive`, `model.int8.onnx`, `lexicon-zh.txt`) after verifying real synthesis.
- Shipped runtime & DX upgrades:
  - `AgentSession`: playout-clock interrupted history reconciliation, `TurnDecisionEngine` wiring, `AsyncStreamingAsr` + `ThreadedAsyncAsrAdapter`, `StreamingInputTTSProvider` + `RealtimeSpeechProvider`, `SessionScenarioRunner`.
  - `OpenAICompatibleLlm` (`src/open_voice_agent/llm/openai_compat.py`): zero-core-dep SSE streaming (`aiohttp` / stdlib `urllib.request` fallback), `from_env()`, cooperative `aclose()`, `finally:` TTFT metrics, strict `AsyncGenerator[str, None]` typing.
  - `VoiceAgent` (`src/open_voice_agent/agent.py`): 10-line `mock()`, `from_env()`, `ask()`, `evaluate_turn()`, `serve_browser()` facade.
  - `ova bench` (`src/open_voice_agent/evaluation/scenario_benchmark.py`): `default`, `barge-in-stress`, `fault-injection` suites.
  - Browser Studio UI (`index.html`, `styles.css`, `app.js`, `audio-worklet.js`): Voice Runtime Studio layout with always-visible 4-cell Runtime Truth Strip (E2E latency, Playout Truth progress bar, Smart Turn decision/reason, Barge-in count), Smart Turn header pill, dual-layer state-reactive oscilloscope waveform, Developer Lab open by default, 1024-sample worklet, fixed latency double-counting, and `TurnDecisionMessage` in `protocol/browser_outbound.py`.
- Updated `pyproject.toml` mypy overrides for optional `turnpilot` / `turnpilot.*` and added `.models/` to `.gitignore`.

### Docs & 2026 Strategy
- Updated `README.md`, `README.zh-CN.md`, `docs/README.md`, `docs/api-design.md`, `docs/api-compatibility.md`, `docs/roadmap.md`, `docs/open-source-landscape.md`, `docs/protocol.md`, `docs/providers.md`, plus `docs/rfc-voice-stack-strategy-2026-12.md`.

## 2. Executed & Verified (Python 3.12.9 `.venv` + Full Extras + Real Neural Models)

### Quality Gates (All Pass)
- `uv sync --extra browser --extra asr --extra llm --extra tts --extra dev --extra test`: **PASS** (`sherpa-onnx==1.13.4`, `onnxruntime`, `aiohttp`, `numpy`; `.venv/bin/*` shebangs refreshed).
- `.venv/bin/ruff check src tests examples`: **PASS** (`All checks passed!`).
- `.venv/bin/python -m mypy --python-version 3.12 src examples/custom_llm.py`: **PASS** (`Success: no issues found in 64 source files`).
- `.venv/bin/python -m pytest -q --cov=open_voice_agent`: **PASS** (`313 passed, 10 skipped`, **Total coverage: 90.24%** >= `fail_under = 90.0%`).
- Frontend protocol & DOM E2E (`browser_outbound.py` -> `app.js` in Node.js): **PASS** (17/17 assertions + demo/error/version-mismatch/stopped/clear edge cases).
- `ova demo` + `ova bench` (`default`, `barge-in-stress`, `fault-injection`) + `examples/custom_llm.py`: **ALL PASS**.

### Real Local Neural Models Verified on `chico-mac` (`.models/`, gitignored)
- **Silero VAD v6.2.1** (`.models/silero_vad.onnx`, `sample-question.wav` 3232 ms):
  - `inference_ms`: `14.354`, `realtime_factor`: `0.004441`, `speech_frames`: `92`, `probability_p50`: `0.999946`.
- **X-ASR 160ms streaming zh-en int8** (`.models/x-asr`, `sample-question.wav`):
  - `partial_updates`: `10`, `first_partial_ms`: `960.09`, `final_text`: `"你好， 请用一句话介绍你自己"`, `realtime_factor`: `0.990358`.
- **Kokoro TTS int8 multi-lang v1.1** (`.models/kokoro`, speaker 30):
  - `frames`: `4`, `audio_duration_ms`: `6671`, `total_bytes`: `320246`, `first_frame_ms`: `572.11`, `total_ms`: `3925.95`, `realtime_factor`: `0.5885`.
- **Live Localhost WebSocket E2E (Real Silero VAD + Real X-ASR + Real Kokoro TTS)**: **PASS**
  - Streamed real 16kHz `sample-question.wav` over `/ws/vad`:
  - `transcript_final`: `"你好， 请用一句话介绍你自己"` (`asr_final: 265.779 ms`)
  - `audio_frames`: `2`, `audio_duration_ms`: `5356`, `audio_bytes`: `257074` (`tts_first_audio: 1938.85 ms`, `audio_first_sent: 1939.416 ms`).

## 3. Remaining Recorded Items (Host-Only / User Action Required)

1. **Real LLM backend activation**:
   - Local `ollama 0.32.6` is installed on `chico-mac`, but `ollama serve` is not currently running (port `11434` refused) and no cloud API keys (`OPENAI_API_KEY` / `DEEPSEEK_API_KEY` / `DASHSCOPE_API_KEY`) are set in the shell environment.
   - **Option A — 100% Local Ollama** (port `8766` avoids occupied `8765`):
     ```bash
     ollama serve &
     ollama pull qwen3:4b-instruct
     cd /Users/haorangong/Github/voice/open-voice-agent
     .venv/bin/ova browser --port 8766 \
       --model .models/silero_vad.onnx \
       --asr --asr-model-dir .models/x-asr \
       --llm --llm-provider ollama --llm-model qwen3:4b-instruct \
       --tts --tts-model-dir .models/kokoro
     ```
   - **Option B — OpenAI-Compatible API** (OpenAI / DeepSeek / Qwen / SiliconFlow / Groq):
     ```bash
     export OPENAI_API_KEY="sk-..."
     export OPENAI_BASE_URL="..." # optional for DeepSeek/Qwen/etc.
     cd /Users/haorangong/Github/voice/open-voice-agent
     .venv/bin/ova browser --port 8766 \
       --model .models/silero_vad.onnx \
       --asr --asr-model-dir .models/x-asr \
       --llm --llm-provider openai --llm-model gpt-4o-mini \
       --tts --tts-model-dir .models/kokoro
     ```
2. **Real GUI browser visual & physical microphone check**: Automated browser launch is blocked by safety policy. Open `127.0.0.1:8766` in Chrome/Safari after starting the server above to test live microphone capture and Studio UI playback.
3. **Git commit & push**: Pending explicit user approval:
   ```bash
   git add -A
   git commit -m "refactor!: zero-legacy v0.2 runtime, VoiceAgent/OpenAI-compat/ova bench, Studio UI, and real Kokoro checksum update"
   git push origin main
   ```
