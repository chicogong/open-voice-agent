# Provider contracts and capabilities

## Status

Provider capabilities and structural contracts are implemented. Session-level
warmup, close ordering, and runtime capability enforcement are not implemented
yet. The declarations below describe adapter behavior; they are not a provider
registry or automatic selection system.

## Capability model

Every typed provider publishes one immutable `ProviderCapabilities` value:

| Field | Meaning |
| --- | --- |
| `stage` | `asr`, `llm`, or `tts`; prevents configuration from silently swapping roles |
| `streaming_input` | input can arrive incrementally instead of as one complete value |
| `streaming_output` | partial text/audio can be consumed before the operation finishes |
| `cancellation` | `none`, `cooperative`, or provider-native cancellation |
| `warmup` | an explicit async warmup method is available |
| `metrics` | the adapter exposes provider/model metrics beyond session timing |
| `languages` | known language identifiers; empty means unspecified, not all languages |
| `sample_rates` | accepted ASR input or produced TTS output rates; empty means not applicable/unspecified |

`cooperative` means cancellation is observed when the async iterator/task is
closed and the adapter actively stops or releases its work. It does not claim a
remote provider has a native cancellation API.

## Current matrix

| Adapter | Stage | Input | Output | Cancellation | Warmup | Metrics | Language/rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `FakeASR` | ASR | batch utterance | final | cooperative | no | no | unspecified |
| `SherpaOnnxRecognizer` | ASR | streaming PCM | partial + final | cooperative between frames | no | no | zh/en, 16kHz |
| `FakeLLM` | LLM | final transcript | streaming text | cooperative | no | no | unspecified |
| `OllamaStreamingLlm` | LLM | final transcript | streaming text | cooperative HTTP close | yes | token/timing | model-dependent |
| `FakeTTS` | TTS | text chunk | audio frame | cooperative | no | no | 24kHz |
| `KokoroStreamingTts` | TTS | text chunk | callback PCM frames | cooperative stop event | constructor load | no | zh/en, 24kHz |

## Contracts

- `UtteranceASRProvider` is the explicit batch boundary used by the current
  deterministic `SessionRuntime`.
- `StreamingAsrProvider` creates one isolated incremental ASR stream per utterance.
- `LLMProvider` streams text chunks.
- `TTSProvider` streams acknowledgeable `AudioFrame` values.
- `WarmableProvider` and `AsyncCloseableProvider` are optional lifecycle protocols.

`ASRProvider` remains a compatibility alias for `UtteranceASRProvider`. New live
pipeline code should not use that ambiguous name.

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

## Rules for future adapters

1. Capabilities describe tested behavior, not desired behavior.
2. Configurable model traits remain unspecified until known for the instance.
3. A class-level language list is valid only when the adapter pins that model family.
4. Cancellation mode needs a slow-operation test.
5. Warmup must be idempotent from the session's perspective.
6. `aclose()` must be idempotent and must not close resources owned by another session.
7. Session timing remains available even when provider-specific `metrics` is false.

## Next implementation

The unified `AgentSession` should:

1. validate the configured stage against each capability declaration;
2. warm providers once before accepting audio;
3. close turn streams before shared providers;
4. close providers in reverse construction order;
5. report warmup/close failures as lifecycle events;
6. reject an adapter whose claimed capability fails its conformance test.
