# Provider contracts and capabilities

## Status

Provider capabilities, structural contracts, and the core
`ProviderLifecycleManager` are implemented. `SessionRuntime` validates stage
metadata, blocks work until declared warmup completes, and closes owned
providers in reverse stage order. The browser application shares one manager
for ASR/LLM/TTS warmup across connection-scoped `AgentSession` instances.
Streaming ASR streams are utterance-scoped inside `AgentSession`. These
declarations are not a provider registry or automatic selection system.

## Capability model

Every typed provider publishes one immutable `ProviderCapabilities` value:

| Field | Meaning |
| --- | --- |
| `stage` | `asr`, `llm`, or `tts`; prevents configuration from silently swapping roles |
| `streaming_input` | input can arrive incrementally instead of as one complete value |
| `streaming_output` | partial text/audio can be consumed before the operation finishes |
| `cancellation` | `none`, `cooperative`, or provider-native cancellation |
| `warmup` | an explicit async warmup method is available |
| `async_close` | an explicit async resource-release method is available |
| `metrics` | the adapter exposes provider/model metrics beyond session timing |
| `languages` | known language identifiers; empty means unspecified, not all languages |
| `sample_rates` | accepted ASR input or produced TTS output rates; empty means not applicable/unspecified |

`cooperative` means cancellation is observed when the async iterator/task is
closed and the adapter actively stops or releases its work. It does not claim a
remote provider has a native cancellation API.

## Current matrix

| Adapter | Stage | Input | Output | Cancellation | Warmup | Async close | Metrics | Language/rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `FakeASR` | ASR | batch utterance | final | cooperative | no | no | no | unspecified |
| `SherpaOnnxRecognizer` | ASR | streaming PCM | partial + final | cooperative between frames | no | no | no | zh/en, 16kHz |
| `FfVoiceBufferedAsr` | ASR | streaming PCM buffer | final after endpoint | none during Whisper inference | constructor load | no | backend-specific | auto/zh/en, 16kHz |
| `FfVoiceLiveAsr` | ASR | streaming PCM | partial + final | cooperative compute abort | constructor load, sequential reuse | no | backend-specific | auto/zh/en, 16kHz |
| `FakeLLM` | LLM | final transcript | streaming text | cooperative | no | no | no | unspecified |
| `OllamaStreamingLlm` | LLM | final transcript | streaming text | cooperative HTTP close | yes | no | token/timing | model-dependent |
| `OpenAICompatibleLlm` | LLM | final transcript / history | streaming SSE text | cooperative stream close (`aclose`) | no | no | token/timing | endpoint-dependent |
| `FakeTTS` | TTS | text chunk | audio frame | cooperative | no | no | no | 24kHz |
| `KokoroStreamingTts` | TTS | text chunk | callback PCM frames | cooperative stop event | constructor load | no | no | zh/en, 24kHz |
| `FlowTtsBufferedProvider` | TTS | text chunk | buffered PCM frames | none during HTTP request | no | no | no | zh/en/ja/ko, 24kHz |

The two buffered adapters deliberately include `Buffered` in their public
names. `ffvoice-engine` 0.8.3 accepts PCM incrementally at the Open Voice Agent
boundary but runs one `transcribe_buffer` call after the endpoint. `flow-tts`
0.1.0 consumes an SSE response internally before its Python iterator yields.
Neither adapter is eligible for the default low-latency profile until its
upstream operation supports prompt cancellation and observable partial output.

`FfVoiceLiveAsr` targets the unreleased ffvoice v0.9 live-caption API. It
bridges background callbacks into the synchronous OVA stream contract, reuses
one loaded model across sequential utterances, and rejects concurrent streams.
Its `reset()` path cancels queued work and requests whisper.cpp cooperative
abort. OVA remains the utterance endpoint owner, so ordinary internal silence
does not split short Whisper jobs; safety-limit finals are joined in order and
partials include the already-finalized prefix. Until a compatible artifact is published, use a local v0.9 build; the
existing `ffvoice>=0.8.3,<0.9` extra remains buffered-only.

Both ffvoice adapters accept the immutable `FfVoiceAsrConfig`, so model path,
language, thread count, and live partial cadence are independent of browser or
transport arguments. A source build with the live API can be measured at real
audio pace without starting the browser:

```bash
ova asr validate sample.wav \
  --provider ffvoice-live \
  --model-path /path/to/ggml-tiny.bin \
  --realtime
```

The JSON report separates first-partial latency from `finish()` latency. It is
single-sample software evidence, not a microphone benchmark or a P50/P95 claim.

## Contracts

- `UtteranceASRProvider` is the explicit batch boundary used by the deterministic `SessionRuntime`.
- `StreamingAsrProvider` and `AsyncStreamingAsrProvider` (with `ThreadedAsyncAsrAdapter`) create one isolated incremental ASR stream per utterance.
- `LLMProvider` and `ConversationalLLMProvider` stream text chunks.
- `TTSProvider` and `StreamingInputTTSProvider` stream acknowledgeable `AudioFrame` values.
- `RealtimeSpeechProvider` defines the native bidirectional Speech-to-Speech session boundary.
- `TurnDecisionEngine` gates backchannels, echo, and deliberate barge-in.
- `WarmableProvider` and `AsyncCloseableProvider` are optional lifecycle protocols.

## Custom LLM example

```python
from open_voice_agent.runtime import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)


class EchoLlm:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    async def stream(self, transcript: str):
        yield f"You said: {transcript}"
```

Python structural typing means the adapter does not inherit a framework base
class. The conformance suite checks the required attributes and observed
behavior.

## Lifecycle and ownership

`SessionRuntime` borrows providers by default. Set `own_providers=True` only
when that session created the provider instances and is responsible for
releasing them:

```python
runtime = SessionRuntime(..., own_providers=True)
await runtime.warmup()
result = await runtime.start_round("round-1", pcm)
await runtime.close()
```

- stage/capability mismatches fail during session construction;
- a provider declaring `warmup=True` must implement async `warmup()`;
- no round starts until all declared warmups have completed;
- successful warmups are retained if a later provider fails, so retry does not
  repeat them;
- only owned providers declaring `async_close=True` receive `aclose()`;
- close runs TTS, LLM, then ASR, attempts every provider, and aggregates failures;
- warmup and close are idempotent from the manager's perspective.

`create_browser_app(...)` likewise borrows caller-supplied providers unless
`own_providers=True`. The CLI server constructs its own providers and transfers
ownership to the application. WebSocket sessions always borrow the shared
application lifecycle, so one disconnect cannot close resources used by other
connections.

## Rules for future adapters

1. Capabilities describe tested behavior, not desired behavior.
2. Configurable model traits remain unspecified until known for the instance.
3. A class-level language list is valid only when the adapter pins that model family.
4. Cancellation mode needs a slow-operation test.
5. Warmup must be idempotent from the session's perspective.
6. `aclose()` must be idempotent and must not close resources owned by another session.
7. Session timing remains available even when provider-specific `metrics` is false.
8. A wrapper around a buffered SDK must publish `streaming_output=False` even
   when the upstream method includes `stream` in its name.

## Remaining implementation

`AgentSession` now reuses this lifecycle behavior. Remaining work is to:

1. distinguish session-owned providers from explicitly shared application providers;
2. close turn streams before session-owned providers;
3. expose warmup/close failures as typed lifecycle events;
4. reject an adapter whose claimed capability fails its conformance test.
