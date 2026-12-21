# Open Voice Agent

[English](https://github.com/chicogong/open-voice-agent#readme) | [简体中文](https://github.com/chicogong/open-voice-agent/blob/main/README.zh-CN.md)

A zero-core-dependency, provider-neutral Python runtime for interruptible
realtime voice agents.

Open Voice Agent solves the hard boundary between a voice demo and a
trustworthy conversation runtime: when a turn starts and ends, how backchannels
and echo differ from deliberate barge-in, which stale outputs must be dropped,
and what audio the user actually heard.

## Why Open Voice Agent

| Capability | What is different here |
| --- | --- |
| Zero-dependency core | `dependencies = []` — pure-Python async runtime (`AgentSession`, `RoundController`, `PlaybackLedger`, `TurnDecisionEngine`) imports cleanly without `numpy` or ML runtimes |
| Playout-truth interruption | Generated, sent, and browser-acknowledged-played audio are tracked separately; interrupted turns reconcile conversation history strictly from what the user actually heard |
| Default-on Smart Turn | `TurnDecisionEngine` (`LocalRuleTurnEngine` / `TurnPilotBridgeAdapter`) gates backchannel, echo, and deliberate barge-in out of the box with no vendor license lock-in |
| Local + Cloud LLMs | Runs local Ollama (`qwen3:4b-instruct`) or any OpenAI-compatible SSE endpoint (OpenAI, DeepSeek, Qwen, Groq, SiliconFlow, vLLM) with zero extra dependencies |
| 10-line DX + deep control | Start with `VoiceAgent.mock()` / `VoiceAgent.from_env()`, or drop down to `AgentSession.from_config(...)` for full event/lifecycle control |
| 5 Real Studio Personas | Live hot-switching across 5 real personas (`Nova`, `林工`, `Alex`, `苏总监`, `小安`) updating real LLM prompts and Kokoro TTS voice/speed via `/api/personas` & WebSocket |
| Production-loop benchmarks | `ova bench` runs multi-turn `default`, `barge-in-stress`, and `fault-injection` suites; verified 4-model local E2E benchmark vs 2026 frameworks in [Benchmarks](docs/benchmarks-and-comparison.md) |

## Architecture

```mermaid
flowchart LR
    Mic["Browser mic (1024-sample Worklet)"] --> PCM["Stateful PCM 16kHz"]
    PCM --> VAD["Silero VAD + endpoint policy"]
    VAD --> ASR["AsyncStreamingAsr (X-ASR / ffvoice)"]
    ASR --> Turn["TurnDecisionEngine (Smart Turn)"]
    Turn --> LLM["Ollama / OpenAICompatibleLlm"]
    LLM --> TTS["Kokoro / StreamingInputTTS"]
    TTS --> Audio["Web Audio"]
    Audio --> Ack["Playout ACK -> History reconciliation"]
    Turn -. "deliberate barge-in" .-> Cancel["Turn-scoped cancellation"]
    Cancel -.-> LLM
    Cancel -.-> TTS
```

Every stage is an adapter behind typed protocols in `open_voice_agent.runtime`.
Native speech-to-speech models (`RealtimeSpeechProvider`) share the same
session boundary.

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
├── personas.py    # 5 built-in real voice personas (LLM prompt + TTS speaker/speed)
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
