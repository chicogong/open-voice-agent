# Contributing

Open Voice Agent v2 prioritizes clarity, low-latency streaming turn semantics, and
minimal surface area over framework bloat. Every change should keep cancellation,
audio framing, and state transitions easy to read and verify.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run all six CI quality gates locally before opening a PR:

```bash
ruff check src tests scripts examples
mypy src/open_voice_agent
python scripts/check_docs.py
python scripts/audit_privacy.py
node --check src/open_voice_agent/web/app.js
pytest --cov=open_voice_agent --cov-report=term-missing -q tests
```

## Source layout

| File | Responsibility |
| --- | --- |
| `src/open_voice_agent/config.py` | Single-source `VoiceConfig` dataclass and `OVA_*` env / CLI overrides |
| `src/open_voice_agent/vad.py` | Silero ONNX VAD + adaptive energy fallback + multi-frame speech onset/abort |
| `src/open_voice_agent/asr.py` | Streaming WebSocket ASR client (binary PCM16LE frames + `end` / `reset`) |
| `src/open_voice_agent/llm.py` | Streaming OpenAI-compatible SSE client + clause-level `SentenceChunker` |
| `src/open_voice_agent/tts.py` | Streaming WebSocket TTS client with warmup, stale-socket recovery, and `Pcm16Aligner` |
| `src/open_voice_agent/session.py` | Single-pipeline `VoiceSession` orchestrator with strict `turn_id` barge-in cancellation |
| `src/open_voice_agent/server.py` | `aiohttp` WebSocket + static file server (`ova` entrypoint) |
| `src/open_voice_agent/web/` | Zero-build single-page voice UI (`index.html`, `style.css`, `app.js` with `AudioWorklet`) |

## Engineering rules

1. Keep the pipeline linear and legible: `VAD -> Streaming ASR -> Streaming LLM -> Streaming TTS`.
2. Tag every turn with a monotonically increasing `turn_id` and drop stale frames at the boundary.
3. Keep turn cancellation strictly separate from WebSocket / session teardown.
4. Keep audio framing byte-aligned (PCM16LE, even byte boundaries) and pop-free in `AudioWorklet`.
5. Never commit personal paths, private IPs, hostnames, API keys, or recorded personal audio.
6. Update `README.md` and `README.zh-CN.md` together when CLI flags, env vars, or architecture change.

## Pull requests

- Keep PRs focused on one behavior, bug fix, or protocol improvement.
- State exact commands executed and clearly separate unit tests from live L40/L20 or browser E2E runs.
