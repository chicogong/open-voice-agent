# Open Voice Agent

[English](https://github.com/chicogong/open-voice-agent#readme) | [简体中文](https://github.com/chicogong/open-voice-agent/blob/main/README.zh-CN.md)

A local-first, provider-neutral runtime for interruptible realtime voice agents.

Open Voice Agent focuses on the hard boundary between a voice demo and a
trustworthy conversation runtime: when a turn starts and ends, what a barge-in
cancels, which late output must be rejected, and what audio the client actually
played.

> Status: pre-alpha (`0.1.0.dev0`). The local cascaded pipeline is executable
> and model-tested. The Python API and WebSocket protocol are not stable yet.

## What works today

| Available now | Current boundary |
| --- | --- |
| Local conversation UI: VAD -> streaming ASR -> LLM -> streaming TTS, plus audio-file test input | Loopback only; no authentication or TLS; file tests do not prove a physical microphone |
| Turn-scoped barge-in and stale-output rejection | Semantic completion and false-interruption recovery are not implemented |
| Generated/sent/played audio accounting and latency events | Headless playback is not physical speaker or echo validation |
| Replaceable typed providers with warmup and close lifecycle | The public Python facade remains experimental |
| Deterministic replay and labeled VAD reports | Current labeled controls are synthetic/local; a consented device corpus is still needed |
| CI on Python 3.10–3.13 plus opt-in real-model/browser gates | CI does not download models or contact real providers |

The active feature backlog and release gates live only in the
[Roadmap](docs/roadmap.md). Evidence levels and exact reproduction commands are
in [Testing](docs/testing.md).

## Why it is useful

| Capability | What is different here |
| --- | --- |
| Correct interruption | Work is scoped to a turn; stale ASR, LLM, TTS, and transport output is rejected |
| Playback truth | Generated, sent, and browser-acknowledged audio are separate facts |
| Measurable latency | One monotonic timeline covers VAD end through browser playback |
| Local validation | Silero, X-ASR, Qwen3, and Kokoro are exercised as real models, not only mocked |
| Replaceable components | ASR, LLM, TTS, VAD policy, and transport boundaries are kept separate |
| Reproducible models | Local model downloads are pinned and checksum-verified |

This project is intentionally narrower than LiveKit Agents, Pipecat, or TEN. It
does not yet provide production WebRTC, telephony, deployment orchestration, or
a large provider catalog.

## Current pipeline

```mermaid
flowchart LR
    Mic["Browser microphone"] --> PCM["PCM normalization"]
    PCM --> VAD["Silero VAD + endpoint policy"]
    VAD --> ASR["X-ASR via sherpa-onnx"]
    ASR --> LLM["Qwen3 via Ollama"]
    LLM --> Split["Sentence stream"]
    Split --> TTS["Kokoro via sherpa-onnx"]
    TTS --> Audio["Web Audio"]
    Audio --> Ack["Playback acknowledgement"]
    VAD -. "barge-in" .-> Cancel["Turn-scoped cancellation"]
    Cancel -.-> LLM
    Cancel -.-> TTS
```

All model and transport implementations shown above are adapters. The runtime
contracts are intended to support alternatives.

## Quick start

### Try the full interaction loop without models

After installing the browser dependencies, one command opens an explicit,
zero-download demonstration:

```bash
uv sync --frozen --extra browser
uv run ova browser --mock
```

Open <http://127.0.0.1:8765> and select **Use sample audio**. You can inject the
sample repeatedly, choose another audio file, keep multiple turns on one
connection, and inspect sent/played audio plus latency evidence. The page is
visibly labeled **Mock demo**. It uses deterministic VAD, a fixed transcript,
a deterministic response, and valid synthetic PCM; it never reads credentials,
contacts an API, or downloads a model. This proves the browser/WebSocket/turn/
playback interaction path only. It does not prove recognition quality, a real
provider, a physical microphone, a physical speaker, or user acceptance.

### Requirements

- Python 3.10–3.13
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) for the local LLM path
- macOS or Linux; the current real-model baseline was measured on Apple Silicon

### Run the complete local browser pipeline

```bash
git clone https://github.com/chicogong/open-voice-agent.git
cd open-voice-agent

uv sync --frozen --extra dev --extra browser --extra asr --extra llm --extra tts
uv run ova vad download
uv run ova asr download
uv run ova tts download

ollama pull qwen3:4b-instruct
ollama serve
```

With those models cached, verify the complete software path against its
60-second warm-start budget:

```bash
uv run ova quickstart --golden-run --json
```

The command has a hard 60-second timeout and covers local provider construction,
warmup, bundled audio -> ASR -> LLM -> TTS, and a decodable output WAV. It exits
non-zero on timeout or an incomplete stage. The CLI runs the cascade in a bounded
worker process, so synchronous model loading cannot silently exceed the budget.
On timeout the CLI terminates the worker process tree; an already-running
external Ollama service is outside that tree and is never stopped.
This is a software readiness gate;
it does not open a microphone, play a physical speaker, or replace the device
acceptance below.

Then, in another terminal, use the fixed preflight and start path:

```bash
uv run ova doctor
uv run ova start
```

Open <http://127.0.0.1:8765>, select **Start listening**, grant microphone
permission, speak, and pause. The page shows VAD events, partial/final
transcripts, streamed response text, playback accounting, and per-turn latency.
Follow [First physical conversation in 15 minutes](docs/first-conversation.md)
to record cache warmth, physical routes, audible completion, and a real spoken
barge-in without confusing browser or CI evidence for a device result.

The browser connection retains the six most recent completed exchanges for
follow-up questions. Failed or interrupted partial turns are excluded. Built-in
and uploaded audio can also be injected repeatedly over one connection for
multi-turn software regression; that still does not prove a physical device.

The server binds to loopback by default. Do not expose it publicly: the current
diagnostics transport has no authentication or TLS.

### Run only what you need

| Goal | Command |
| --- | --- |
| Check the fixed full local profile | `uv run ova doctor` |
| Prove the warm cached cascade within 60 seconds | `uv run ova quickstart --golden-run --json` |
| Start the fixed full local profile | `uv run ova start` |
| VAD diagnostics | `uv run ova browser` |
| VAD + streaming ASR | `uv run ova browser --asr` |
| VAD + ASR + LLM | `uv run ova browser --asr --llm` |
| Full ASR + LLM + TTS | `uv run ova browser --asr --llm --tts` |
| Deterministic interruption demo | `uv run ova demo` |
| Validate one WAV with VAD | `uv run ova vad validate sample.wav` |
| Benchmark a labeled VAD corpus | `uv run ova vad benchmark manifest.json --output-dir reports` |
| Validate one WAV with ASR | `uv run ova asr validate sample.wav` |
| Measure optional ffvoice live ASR | `uv run ova asr validate sample.wav --provider ffvoice-live --model-path model.bin --realtime` |
| Measure one LLM prompt | `uv run ova llm validate "Answer briefly: hello"` |
| Measure TTS and write a WAV | `uv run ova tts validate "Hello"` |
| Verify a replay corpus | `uv run ova replay check manifest.json` |

## Python integration (experimental)

The CLI is the supported entrypoint today. Provider and runtime APIs are typed,
but remain pre-1.0 and may change. Core construction uses immutable config and
a typed provider bundle; the browser helper can still accept a custom provider:

```python
from aiohttp import web

from open_voice_agent.runtime import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.transport import create_browser_app


class EchoLlm:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    async def stream(self, transcript: str):
        yield f"You said: {transcript}"


app = create_browser_app(enable_asr=True, llm_provider=EchoLlm())
web.run_app(app, host="127.0.0.1", port=8765)
```

For a custom transport, construct the core with
`AgentSession.from_config(AgentSessionConfig(...), AgentProviders(...), ...)`.
`TurnPolicy` controls speech interruption, programmatic turn replacement, and
TTS sentence sizing without mixing in acoustic VAD thresholds. See the
[executable custom LLM adapter](examples/custom_llm.py).

The single-consumer `SessionEventSink` receives immutable, session-sequenced
`SessionEvent` values for lifecycle, turn state, assistant text, playback,
cancellation, policy rejection, latency, and provider errors. Delivery is FIFO
and isolated: a slow or failed sink does not delay or become a Provider failure.
User transcripts are not event payloads; played text and raw Provider error
messages require explicit privacy opt-in. Transports map only the events their
wire protocol supports; core events contain no JSON message names or transport
fields.

Install the `browser` and `asr` extras for this example. The planned stable API
is described in [API and package design](docs/api-design.md).

## Validation status

The current repository gate includes:

- deterministic lifecycle, cancellation, playback, VAD, typed protocol, replay-manifest, and adapter tests;
- read-only GitHub CI across Python 3.10–3.13 with lint, strict typing, coverage, build, and isolated import gates;
- strict Ruff and mypy checks;
- at least 90% source coverage;
- optional real-model gates for Silero, X-ASR, Ollama/Qwen3, and Kokoro;
- a real Chromium fake-microphone E2E through Web Audio playback;
- clean wheel build and isolated installation verification.

See [Testing](docs/testing.md) for reproducible commands and the distinction
between unit, model, browser, and physical-device evidence.

## Project structure

```text
src/open_voice_agent/
├── runtime/      # turn lifecycle, cancellation, playback, latency, contracts
├── audio/        # transport-independent PCM normalization
├── vad/          # acoustic VAD, endpoint policy, profiles, evaluation
├── asr/          # streaming ASR contract, local adapter, model validation
├── llm/          # streaming LLM adapter and coordinator compatibility import
├── tts/          # sentence streaming, local TTS adapter, model validation
├── transport/    # browser/WebSocket adapter
└── browser/      # local conversation UI and opt-in Developer Lab
```

`AgentSession` now owns streaming ASR utterances and the complete browser turn:
round identity, LLM/TTS tasks, interruption, playback, latency, and shared
provider lifecycle. `BrowserVadSession` emits typed speech actions and no
longer owns a recognizer. Deterministic replay uses the same public session
core; the legacy batch-ASR input contract in `SessionRuntime` remains an
explicit compatibility boundary.

## Documentation

- [Documentation guide](docs/README.md)
- [Architecture](docs/architecture.md)
- [API and package design](docs/api-design.md)
- [API compatibility policy](docs/api-compatibility.md)
- [Provider contracts and capabilities](docs/providers.md)
- [WebSocket protocol](docs/protocol.md)
- [Roadmap](docs/roadmap.md)
- [Contributing and engineering rules](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Testing](docs/testing.md)
- [Deterministic replay](docs/replay.md)
- [VAD validation](docs/vad-validation.md)
- [Local VAD control corpus](docs/vad-corpus.md)
- [ASR validation](docs/asr-validation.md)
- [LLM validation](docs/llm-validation.md)
- [TTS and playback validation](docs/tts-validation.md)
- [Turn latency validation](docs/latency-validation.md)
- [Open-source landscape](docs/open-source-landscape.md)
- [Provider and model resources](docs/resources.md)

## Roadmap direction

The current milestone is **M1: stable session surface**: typed configuration,
one event/metrics boundary, smaller browser and CLI assembly modules, and a
third-party adapter contract test. In parallel, M2 collects consented
real-device VAD evidence and reproducible per-stage latency percentiles.

Detailed acceptance criteria are in [Roadmap](docs/roadmap.md).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before changing public contracts,
protocol messages, model pins, or turn semantics. Small adapters are welcome,
but each one must prove streaming, cancellation, latency, failure, and license
behavior.

## License

MIT. Optional dependencies and model artifacts retain their own licenses.
