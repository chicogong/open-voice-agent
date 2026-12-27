# Open Voice Agent v2

Minimal, low-latency streaming voice agent pipeline:

`Mic (16 kHz PCM) -> Silero VAD (ONNX) -> Streaming ASR -> Streaming LLM (SSE) -> Eager Clause Chunker -> Streaming TTS (24 kHz PCM) -> Continuous AudioWorklet Player`

## Architecture

12 core files, ~2,000 lines total, zero frontend frameworks or bundlers:

- `config.py`: Single dataclass configuration with `OVA_*` environment overrides.
- `vad.py`: Silero VAD ONNX v5 (32 ms frames, 256 ms pre-roll, `speech_start` / `speech_chunk` / `speech_end` / `speech_abort`).
- `asr.py`: Persistent WebSocket streaming ASR client (`json-pcm` binary frames -> `partial` / `final`).
- `llm.py`: OpenAI-compatible SSE streaming client with eager first-clause `SentenceChunker` and Markdown stripping.
- `tts.py`: Streaming CosyVoice3 WebSocket client with connection warmup, stale-socket transparent retry, and `Pcm16Aligner`.
- `session.py`: Single-class `VoiceSession` state machine (`idle` / `listening` / `thinking` / `speaking`) with `turn_id` 4-byte binary audio framing for zero-dirty-frame barge-in.
- `server.py`: `aiohttp` HTTP + `/ws` + `/health` server with graceful session shutdown and `no-store` static headers.
- `web/`: Single-screen OLED voice UI with AudioWorklet phase-preserving 16 kHz mic capture and continuous 24 kHz jitter-buffered ring playback.

## Quickstart

```bash
PYTHONPATH=src python -m open_voice_agent --host 127.0.0.1 --port 8766
```

Configure upstream endpoints via environment variables:

- `OVA_ASR_URL` (default: local streaming ASR WebSocket `/ws/asr`)
- `OVA_LLM_BASE_URL` / `OVA_LLM_MODEL` / `OVA_LLM_API_KEY`
- `OVA_TTS_URL` / `OVA_TTS_SAMPLE_RATE` / `OVA_TTS_VOICE`
- `OVA_VAD_MODEL` / `OVA_SILENCE_MS`

## Verification

```bash
PYTHONPATH=src pytest -v tests
ruff check src tests scripts examples
mypy --ignore-missing-imports src/open_voice_agent
node --check src/open_voice_agent/web/app.js
```
