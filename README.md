# Open Voice Agent · 小O (Xiao O)

<p align="center">
  <img src="docs/assets/xiao-o-mascot.svg" alt="小O (Xiao O) — Open Voice Agent Mascot" width="136" height="136" />
</p>

**v0.5 Desktop Guide · reviewed multi-window automation preview** — [Launch Xiao O on macOS](docs/desktop-guide.md) with `uv sync --frozen --extra llm` then `.venv/bin/ova desktop`. Select a window and ask by voice or text. [Validation and limits](docs/desktop-validation.md).

Build 5 adds a compact listening bar, curved pointers and expanded stop phrases. [Source inventory](docs/desktop-upstreams.md) · [Third-party notices](companions/macos-overlay/THIRD_PARTY_NOTICES.txt)

[English](https://github.com/chicogong/open-voice-agent#readme) | [简体中文](https://github.com/chicogong/open-voice-agent/blob/main/README.zh-CN.md)

[![PyPI](https://img.shields.io/pypi/v/open-voice-agent?color=0284c7&label=pypi)](https://pypi.org/project/open-voice-agent/)
[![Release](https://img.shields.io/github/v/release/chicogong/open-voice-agent?color=111827&label=release)](https://github.com/chicogong/open-voice-agent/releases)
[![CI](https://github.com/chicogong/open-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/chicogong/open-voice-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10--3.13-2563eb.svg)](pyproject.toml)
[![Core Deps](https://img.shields.io/badge/core%20deps-0%20(stdlib)-16a34a.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b.svg)](LICENSE)

A zero-core-dependency, provider-neutral Python runtime for **full-duplex voice × real-time screen vision** agents — plus a lightweight native **macOS L1 Skydive-style floating guide overlay** (`123 KB`, zero Accessibility permission needed).

Open Voice Agent solves the hard boundary between a voice demo and a
trustworthy conversation runtime: when a turn starts and ends, how backchannels
and echo differ from deliberate barge-in, which stale outputs must be dropped,
and what audio the user actually heard.

<p align="center">
  <img src="docs/assets/studio-hero.png" alt="Open Voice Agent Studio — earlier 5-persona local baseline (100% offline, Playout Truth verified); v0.3 ships 8 personas & 3 UIs" width="100%" />
  <br />
  <em>Real 4-model local browser session (Silero VAD + X-ASR + Ollama Qwen3 + Kokoro TTS, 100% offline, $0/min; captured on the earlier 5-persona baseline — v0.3 ships 8 personas &amp; 3 switchable UIs below).</em>
</p>

## Why Open Voice Agent

| Capability | What is different here |
| --- | --- |
| Zero-dependency core | `dependencies = []` — pure-Python async runtime (`AgentSession`, `RoundController`, `PlaybackLedger`, `TurnDecisionEngine`) imports cleanly without `numpy` or ML runtimes |
| Playout-truth interruption | Generated, sent, and browser-acknowledged-played audio are tracked separately; interrupted turns reconcile conversation history strictly from what the user actually heard |
| Default-on Smart Turn | `TurnDecisionEngine` (`LocalRuleTurnEngine`, `SmartTurnEngine` with `LinguisticEotPredictor` / optional `OnnxEotPredictor`, `TurnPilotBridgeAdapter`) gates backchannel, echo, thinking pauses, and deliberate barge-in with no vendor lock-in |
| Streaming Function Calling | `ToolCallingLLMProvider` executes streaming tool calls with mid-tool barge-in cancellation (`0` stale events) and `TurnPolicy.max_response_chars` spoken brevity guardrails |
| Dual-Stream WebSocket TTS | Zero-core-dep `WebSocketStreamingTTSProvider` (`cosyvoice`, `json-pcm`, `cartesia`, `elevenlabs`) cuts live Ollama + L20 CosyVoice-Turbo E2E first-audio to **692.0 ms P50** (`-56.0%` vs Kokoro CPU `1,574.2 ms`) with `0.82 ms` cancel |
| Native S2S & Local/Cloud LLMs | Runs local Ollama (`qwen3:4b-instruct`), any OpenAI-compatible SSE endpoint (OpenAI, DeepSeek, Qwen, Groq, SiliconFlow, vLLM), or zero-dep `WebSocketRealtimeSpeechProvider` (OpenAI Realtime & Gemini Live) |
| 8 Real Studio Personas | Live hot-switching across 8 personas (`Nova`, `林工`, `Alex`, `苏总监`, `小安`, `译者`, `小途`, `纪要官`) with per-agent mode, VAD profile, and hotword metadata |
| 3 Switchable Console UIs | `?ui=studio\|minimal\|broadcast` (`控制台` hardware console, warm `极简` focus companion, dark high-contrast `导播台` interpreter desk) with live multi-turn P50/P95 and `outputLatency` offset |
| Simultaneous Interpretation | Zero-dep `IncrementalSentenceSegmenter` + `SimultaneousTranslator` with debounced speculative pre-translation, LRU cache, rolling context, glossary, and exact-number preservation |
| Local RAG, Memory Tools & Skill | SQLite FTS5 incremental KB (`ova kb`), persistent memory with provenance/TTL (`ova memory`), native LLM tools (`build_memory_tools`/`build_knowledge_tools`), and [`skills/open-voice-agent/SKILL.md`](skills/open-voice-agent/SKILL.md) |
| Neutral 4-Way Benchmarks | `ova bench --four-way --suite barge-in-800ms --turn-engine smart-turn` compares local `$0`, overseas cascaded, CN cloud, and native S2S under `+800 ms` dynamic barge-in; see [Benchmarks & Framework Comparison](docs/benchmarks-and-comparison.md) |

## Use Cases

- **Developer voice copilot**: Pair with MCP servers to delegate tasks, query docs, and hear progress while keeping hands on code.
- **Live bilingual interpretation**: Run `broadcast` desk mode with debounced pre-translation subtitles, exact numeric fidelity, and low-latency target-language TTS.
- **Technical interviews & language coaching**: Use `interviewer` and `coach` personas with SmartTurn EOT to practice natural barge-in and fast follow-ups.
- **Knowledge-grounded briefings & support**: Combine `briefing` / `support` / `concierge` personas with local RAG, persistent memory tools, and slow-tool filler phrases.

## Install, Docker Quickstart & Packaging

```bash
# Zero-core-dependency runtime from PyPI
pip install open-voice-agent
# Or with browser console / streaming extras:
pip install "open-voice-agent[browser,llm]"

# Or run the local console via Docker:
docker compose up --build
python3 scripts/deploy_smoke.py --url http://127.0.0.1:8765
```

Published on [PyPI](https://pypi.org/project/open-voice-agent/) via OIDC Trusted Publishing (`.github/workflows/publish-pypi.yml`, zero stored tokens, signed attestations). See [Knowledge & Memory Architecture](docs/knowledge-and-memory.md) for provenance and TTL design.

## Real-Time Screen Vision & macOS L1 Floating Guide (Skydive-style)

- **Browser Screen Sharing (opt-in, in-memory only)**: Streams `1280px` JPEG (`q=0.82`, ~92 KB) at `1 fps` active / `0.33 fps` idle with **16×16 luma diff deduplication** over WebSocket v1 (`video_frame` / `clear_vision`), automatically cleared on stop or disconnect.
- **Multimodal `OpenAICompatibleLlm` + `point_2d` Grounding**: Zero-dep `LatestFrameBuffer`, `ScreenPoint`, `parse_point_2d()`, and `build_screen_point_tool()` (`highlight_screen_element`) — see [`examples/screen_vision_guide.py`](examples/screen_vision_guide.py).
- **Native macOS Companion (`companions/macos-overlay/`)**: 123 KB Swift 6 / AppKit click-through pulsing ring overlay (needs **zero Accessibility permissions**):

```bash
make -C companions/macos-overlay build
python3 companions/macos-overlay/point_cli.py "the Settings button" \
  --base-url http://127.0.0.1:18303/v1 --model Qwen/Qwen3.5-4B-FP8
```

<p align="center">
  <img src="docs/assets/vision-grounding-demo.png" alt="4K UI Screenshot GUI Grounding — 4/4 point_2d targets hitting exact button centers" width="100%" />
  <br />
  <em>Live <code>Qwen/Qwen3.5-4B-FP8</code> 4K GUI grounding: 4/4 exact button center hits (1.1–1.5 s) and <code>457.3 ms</code> Vision → CosyVoice3 first audio.</em>
</p>

## Verified Latency & Hot-Path Benchmarks (2026-12)

| Stack | First Audio / TTFT | Notes |
| --- | ---: | --- |
| **L40 `Qwen3-4B` + L40 Sherpa ASR + L20 CosyVoice3** | **`343.3 ms`** | Full-chain live streaming voice (`263–475 ms` across personas) |
| **L40 `Qwen3.5-4B-FP8` VLM + L20 CosyVoice3** | **`457.3 ms`** | `107–184 ms` TTFT on 1280px screen frame + 4/4 11px OCR & 4K grounding |
| **Local Ollama `qwen3:4b` + L20 CosyVoice3** | **`692.0 ms P50`** | `-56.0%` vs Kokoro CPU baseline (`0.82 ms` cancel latency) |
| **100% Local Offline CPU (`$0/min`)** | **`1,574.2 ms`** | Silero + X-ASR + Ollama + Kokoro, zero cloud calls |

Warm local runtime hot paths (`scripts/bench_hotpath.py`, bounded LRU + WAL + pre-tokenized snapshots):
`kb_fts5_search` **`378.1 → 1.1 µs` (`344×`)** · `memory_recall` **`188.8 → 0.8 µs` (`236×`)** · `segmenter_push` **`0.55 µs`**.

## 3 Switchable Console UIs (8 Scenario Agents)

Switch live in the header or via `?ui=studio|minimal|broadcast`:

| `studio` (Hardware Console · 8 Channels) | `minimal` (Warm Companion) | `broadcast` (Dark Interpreter Desk) |
| :---: | :---: | :---: |
| ![Studio 8-channel console](docs/assets/ui-studio-8ch.png) | ![Warm minimal companion](docs/assets/ui-minimal-warm.png) | ![Dark broadcast interpreter desk](docs/assets/ui-broadcast-desk.png) |

## Architecture & Playout-Truth Barge-in

<p align="center">
  <img src="docs/assets/barge-in-sequence.svg" alt="Playout-Truth Barge-in, Smart Turn, and Turn-Scoped Cancellation Architecture" width="100%" />
</p>

Every stage is an adapter behind typed protocols in `open_voice_agent.runtime`.
Native speech-to-speech models (`RealtimeSpeechProvider`) share the same
session boundary.

## Latency Breakdown & Developer Lab

<p align="center">
  <img src="docs/assets/latency-waterfall.svg" alt="Real 4-Model Local E2E Latency Waterfall and Streaming TTS Speedup" width="100%" />
</p>

<details>
<summary><strong>Inspect live Developer Lab telemetry (real 4-model browser capture)</strong></summary>

<p align="center">
  <img src="docs/assets/developer-lab.png" alt="Open Voice Agent Developer Lab — 5-stage latency waterfall, Playout Truth, and Smart Turn event timeline" width="100%" />
</p>

</details>

## Quick start

### 1. 10-line Python API (zero downloads)

```python
import asyncio
from open_voice_agent import VoiceAgent


async def main() -> None:
    async with VoiceAgent.mock() as agent:
        reply = await agent.ask("Hello, introduce yourself briefly.")
        print(reply.assistant_text, len(reply.audio_frames))


asyncio.run(main())
```

Switch to any OpenAI-compatible provider (or local Ollama when no API key is set):

```bash
export OVA_LLM_API_KEY="sk-..."
export OVA_LLM_BASE_URL="https://api.deepseek.com/v1"
export OVA_LLM_MODEL="deepseek-chat"
```

```python
async with VoiceAgent.from_env() as agent:
    reply = await agent.ask("Summarize what makes barge-in hard.")
```

### 2. Zero-download browser demo

```bash
uv sync --frozen --extra browser
uv run ova browser --mock
```

Open <http://127.0.0.1:8765> and select **Use sample audio** to inspect live
VAD events, Smart Turn decisions, playback accounting, and per-turn latency.

### 3. Run the multi-turn benchmark suite

```bash
uv run ova bench --suite default
uv run ova bench --suite barge-in-stress
uv run ova bench --suite fault-injection --json
```

### 4. Full local ASR + LLM + TTS voice pipeline

Requirements: Python 3.10–3.13, [uv](https://docs.astral.sh/uv/), and
[Ollama](https://ollama.com/) (or `--llm-provider openai` for cloud/vLLM).

```bash
uv sync --frozen --extra dev --extra browser --extra asr --extra llm --extra tts
uv run ova vad download
uv run ova asr download
uv run ova tts download

ollama pull qwen3:4b-instruct
ollama serve
```

Verify the 60-second warm-start gate, then run preflight and start:

```bash
uv run ova quickstart --golden-run --json
uv run ova doctor
uv run ova start
```

Or run with an OpenAI-compatible cloud/vLLM backend:

```bash
uv run ova browser --asr --llm --llm-provider openai \
  --llm-base-url https://api.deepseek.com/v1 \
  --llm-model deepseek-chat --tts
```

Smart Turn gating is enabled by default; pass `--no-smart-turn` to disable it.
The diagnostics server binds to `127.0.0.1` only — do not expose it publicly
without adding authentication and TLS.

## Common CLI commands

| Goal | Command |
| --- | --- |
| Zero-download browser demo | `uv run ova browser --mock` |
| Deterministic 4-round interruption demo | `uv run ova demo` |
| Multi-turn barge-in / fault benchmarks | `uv run ova bench --suite barge-in-stress` |
| Check recommended local profile | `uv run ova doctor` |
| 60-second warm-start software gate | `uv run ova quickstart --golden-run --json` |
| Start full local voice conversation | `uv run ova start` |
| Browser with OpenAI-compatible LLM | `uv run ova browser --asr --llm --llm-provider openai --tts` |
| Validate VAD / ASR / LLM / TTS | `uv run ova {vad,asr,llm,tts} validate ...` |
| Verify replay corpus checksums | `uv run ova replay check manifest.json` |

## Programmatic server & custom adapters

Configure the browser server declaratively with `BrowserServerConfig`:

```python
from open_voice_agent.transport import BrowserServerConfig, run_browser_server

run_browser_server(
    BrowserServerConfig(
        host="127.0.0.1",
        port=8765,
        enable_asr=True,
        enable_llm=True,
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        enable_tts=True,
        smart_turn=True,
    )
)
```

For custom transports or third-party providers, compose
`AgentSession.from_config(AgentSessionConfig(...), AgentProviders(...), ...)`.
See [`examples/custom_llm.py`](examples/custom_llm.py) for a strictly typed,
executable adapter using only public imports.

## Project structure

```text
src/open_voice_agent/
├── agent.py       # high-level VoiceAgent facade (10-line DX)
├── personas.py    # 8 built-in real voice personas (mode, VAD profile, hotwords, LLM prompt, TTS)
├── knowledge.py   # SQLite FTS5 incremental KB, HTTP RAG & HybridKnowledgeRetriever
├── memory.py      # persistent SQLite memory with provenance/confidence/TTL & native tools
├── interpreter.py # incremental sentence segmenter & debounced simultaneous translator
├── vision.py      # zero-dep frame ring buffer, parse_point_2d & highlight_screen_element tool
├── runtime/       # AgentSession, RoundController, PlaybackLedger, TurnDecisionEngine, events, contracts
├── audio/         # transport-independent stateful PCM normalization
├── vad/           # Silero VAD, adaptive endpoint policy, profiles, evaluation
├── asr/           # StreamingAsr / AsyncStreamingAsr contracts and local adapters
├── llm/           # OllamaStreamingLlm and zero-dep OpenAICompatibleLlm
├── tts/           # sentence & streaming-input TTS contracts, Kokoro adapter
├── evaluation/    # SessionScenarioRunner, ova bench, replay & VAD corpus runners
├── protocol/      # versioned browser WebSocket v1 typed messages
├── transport/     # BrowserServerConfig (zero-dep) and lazy-loaded browser server
└── browser/       # local conversation UI (1024-sample AudioWorklet + Developer Lab)
```

## Documentation

Start with the [Documentation map](docs/README.md):

- **Strategy & Benchmarks**: [Benchmarks & Framework Comparison (2026)](docs/benchmarks-and-comparison.md), [Voice stack strategy RFC (2026-12)](docs/rfc-voice-stack-strategy-2026-12.md), [Open-source landscape (2026)](docs/open-source-landscape.md), [Roadmap](docs/roadmap.md)
- **Architecture & API**: [Architecture](docs/architecture.md), [API design](docs/api-design.md), [API compatibility](docs/api-compatibility.md), [Provider contracts](docs/providers.md), [WebSocket protocol](docs/protocol.md)
- **Verification**: [Testing](docs/testing.md), [15-minute physical conversation](docs/first-conversation.md), [TurnPilot integration & benchmarks](docs/turnpilot-integration-and-benchmarks.md), [Replay](docs/replay.md)
- **Governance**: [Contributing](CONTRIBUTING.md), [Security](SECURITY.md)

## License

MIT. Optional dependencies and model artifacts retain their own licenses.
