# Testing Strategy

## GitHub CI gate

`.github/workflows/ci.yml` runs for every pull request and every push to
`main`. The read-only workflow has four checks:

- `quality` on Python 3.11: frozen lock verification, Ruff, strict mypy,
  branch-aware coverage with the 90% floor, wheel/sdist build, and an isolated
  zero-dependency wheel import;
- `python-3.10`, `python-3.12`, and `python-3.13`: the default deterministic
  suite on every declared Python compatibility version not already covered by
  `quality`.

Third-party Actions are pinned to immutable commits, checkout credentials are
not persisted, permissions are `contents: read`, jobs have timeouts, and stale
runs for the same ref are cancelled. CI intentionally does not download speech
models, contact Ollama, start a real browser cascade, access microphones, or use
repository secrets. Those remain explicit local evidence gates below.

Reproduce the dependency boundary from a clean environment with:

```bash
uv sync --frozen --extra dev --extra test
```

The `test` extra contains only dependencies needed to collect and execute the
default deterministic suite (`numpy`, `soxr`, and `aiohttp`). It does not install
ONNX or Sherpa runtimes, download models, or make skipped real-provider tests
appear to have passed.

## Test layers

1. Unit: lifecycle, cancellation, VAD policy, sentence streaming and playback accounting.
2. Provider contract: partial/final, chunks, EOF, timeout, cancellation and error normalization against fake servers.
3. Replay: deterministic PCM recordings and expected event sequences.
4. Real-provider smoke: isolated by provider and disabled by default.
5. Browser E2E: microphone input, subtitles, audio playback, acknowledgement and reconnect.
6. Load/endurance: fake providers for high concurrency; cost-controlled real-provider runs.
7. Quality: CER/WER, task success, tool accuracy and listening evaluation.
8. Chaos: timeout, 429, 5xx, half-close, slow consumer and late callback.

## P0 scenarios

- normal round;
- interrupt while transcribing, thinking and speaking;
- repeated interruption followed by a successful round;
- late LLM/TTS event from an interrupted round;
- provider returns empty output or fails mid-stream;
- client disconnects during playback;
- sent audio is not acknowledged as played;
- session shutdown with a stuck provider task.

## Initial gates

- core statement coverage >= 90%;
- round/cancellation/playback branch coverage >= 85%;
- zero stale non-fade audio frames after interruption;
- fake-provider 50-session test for 10 minutes without task growth;
- 30-minute/100-round endurance test without cross-round events.

Latency targets are provisional until a reproducible real-provider baseline exists. The browser protocol now distinguishes VAD endpoint, ASR final, LLM first token, first sentence, TTS first audio, server send, browser scheduled playback, and client playback completion. See [Turn latency validation](latency-validation.md).

## Automated v0.1 scenarios

The unit suite currently proves normal completion, interruption during ASR,
three consecutive interruptions followed by clean completion, rejection of a
late TTS frame, generated/sent/played accounting, idempotent playback ACK,
empty ASR output, LLM failure, external task cancellation, and session close.
Provider lifecycle tests additionally prove stage validation, readiness gates,
concurrent-idempotent warmup/close, partial warmup retry, borrowed-resource
protection, reverse close order, and aggregated close failures.
`AgentSession` tests prove browser-independent round transitions, replacement
turn cancellation, shared-provider warmup, connection-safe shutdown, playback
accounting, ASR-stage failure attribution, one turn identity from ASR through
LLM/TTS, immediate cross-task cancellation when TTS fails during a
still-streaming LLM response, and no named task leak after 100 sequential turns.
This is the fast deterministic 100-round gate; it does not replace the separate
30-minute wall-clock endurance run required for a release candidate.

Run both forms through the same bounded single-session harness:

```bash
uv run python scripts/run_endurance.py --rounds 100
uv run python scripts/run_endurance.py --rounds 100 --min-duration-seconds 1800
```

The JSON result records completed rounds, elapsed wall time, environment, and
any surviving named session tasks. The fast run belongs in ordinary regression;
the 1800-second run belongs to the exact release candidate.

## Warm-start software Golden Run gate

After the pinned models are cached and local Ollama is running, the README
warm-start gate executes the complete local cascade with a hard 60-second
budget:

```bash
uv run ova quickstart --golden-run --json
```

The timeout includes provider construction and warmup, bundled PCM input,
streaming ASR, LLM, TTS, software playback acknowledgement, and writing a
decodable output WAV. The CLI enforces the wall-clock budget around a worker
process, including synchronous provider construction and model loading. A
timeout, empty transcript or response, missing audio, or incomplete playback
accounting exits non-zero. On POSIX the worker owns a new process group that is
terminated as a unit; on Windows the CLI requests a tree termination and falls
back to terminating the direct worker. An external Ollama service started before
the command is deliberately outside this ownership boundary. The JSON records `ready_ms`,
`turn_ms`, and `total_ms`; retain cache warmth and hardware beside any result.
This gate does not access a microphone or prove physical speaker playback,
echo behavior, or audible barge-in.

`AgentSessionReplay` tests feed pre-roll and live canonical frames through the
same ASR/response/playback core and reject missing final transcripts before LLM.
Browser protocol tests compare all 11 typed server messages against a checked-in
v1 golden JSON fixture and reject malformed Session events before serialization.
Replay manifest tests enforce schema version, safe relative paths, unique case
IDs, SHA-256 integrity, provenance, license, classification, and outcomes.
Manifest-runner tests exercise stereo 48kHz WAV normalization, completed and
no-speech outcomes, transcript/segment assertions, fresh session ownership, and
JSON, JUnit, and self-contained HTML rendering. Labeled interval tests also
cover VAD speech coverage, false-positive time, false starts, misses, signed
endpoint delay, negative controls, private-data redaction, and aggregate
nearest-rank percentiles.

Run the executable acceptance scenario with `uv run ova demo`.

## VAD model gate

The default unit suite validates frame shape, endpoint policy, noise-floor
adaptation, pre-roll, model acquisition, and WAV replay without a model file.
The model gate additionally runs the real Silero ONNX graph against silence,
deterministic broadband noise, the pinned official speech sample, and a
chunked 48kHz round trip through the streaming input normalizer.

```bash
OVA_SILERO_MODEL=/path/to/silero_vad.onnx \
OVA_VAD_SAMPLE=/path/to/test.wav \
uv run pytest -m model
```

See [VAD validation](vad-validation.md) for provenance, checksums, results, and
the claims these tests do and do not support.

## Browser microphone gate

The zero-download UI regression path is `uv run ova browser --mock`. Its
deterministic providers live in the production package rather than `tests/`,
and the browser E2E covers bundled audio, selected audio, multiple turns on one
connection, stop behavior, mobile overflow, playback acknowledgement, and
console/page errors. Set `OVA_BROWSER_MOCK=1`, `OVA_BROWSER_USE_SAMPLE=1`, and
the three `OVA_EXPECT_*` variables when running the browser test against that
server. This is software interaction evidence, not model, device, or user
evidence.

The browser E2E uses Chromium's fake media device with a real WAV file. It does
not bypass `getUserMedia` or inject WebSocket frames directly. The test checks
the page, permission flow, AudioWorklet, actual browser sample-rate handshake,
binary WebSocket transport, real Silero start/end events, stop handshake, and
browser console/page errors.

```bash
ffmpeg -i /path/to/test.wav -ar 48000 -ac 1 -c:a pcm_s16le /tmp/ova-browser.wav
export OVA_RUN_BROWSER_E2E=1
export OVA_BROWSER_AUDIO=/tmp/ova-browser.wav
export OVA_BROWSER_URL=http://127.0.0.1:8765

uv run python /path/to/with_server.py \
  --server "uv run ova browser --host 127.0.0.1 --port 8765 --model /path/to/silero_vad.onnx" \
  --port 8765 -- uv run pytest tests/e2e/test_browser_vad.py -q
```

See [Browser input validation](browser-validation.md) for the current verdict
and the remaining physical-device boundary.

## Physical first-conversation gate

The single recommended physical acceptance path is
[First physical conversation in 15 minutes](first-conversation.md). It fixes the
model/configuration, defines the cold-versus-hot timer, requires named physical
input and output routes, and requires saying **停一下** while old audio is
audibly playing. The old text and audio must not resume. CI, fake media, and Web
Audio acknowledgements remain lower-layer evidence and cannot satisfy this
gate.

The default runtime suite also verifies Session-wide event sequence ordering,
single-consumer FIFO delivery, slow and failed sink isolation, privacy defaults,
Provider-versus-sink failure classification, and Browser v1 compatibility.

## Streaming ASR model gate

The default suite tests transcript revision/final contracts, VAD pre-roll,
model cache integrity, WAV normalization, browser protocol messages, and ASR
disabled/enabled behavior using deterministic adapters. The optional model gate
executes the real sherpa-onnx graph:

```bash
uv sync --extra dev --extra browser --extra asr
uv run ova asr download

OVA_ASR_MODEL_DIR=/path/to/x-asr-model \
OVA_ASR_SAMPLE=/path/to/pcm.wav \
uv run pytest -m asr_model

uv run ova asr validate /path/to/pcm.wav --model-dir /path/to/x-asr-model
```

To pace canonical frames in real time and expose first-partial plus finalization
latency, add `--realtime`. The same command accepts the optional ffvoice
development adapter:

```bash
uv run ova asr validate /path/to/pcm.wav \
  --provider ffvoice-live \
  --model-path /path/to/ggml-tiny.bin \
  --realtime
```

Keep hardware, model checksum, warmth, and sample count beside any retained
result. One replay is a smoke result and must not be labeled a percentile.

The Chromium gate enables full transcription by adding `--asr` to the browser
server and setting `OVA_EXPECT_ASR=1` for the E2E process.

For the complete ASR + LLM + TTS gate, also start the server with `--llm
--tts` and set `OVA_EXPECT_LLM=1` plus `OVA_EXPECT_TTS=1`. Use a single spoken
utterance followed by sufficient silence. A looping or multi-utterance fixture
can correctly barge-in-cancel playback and is not a valid fixture for the
non-zero played-audio assertion.

## Streaming LLM model gate

The default suite covers Ollama NDJSON parsing and per-WebSocket generation
ownership against deterministic adapters. The optional gate executes the real
local model:

```bash
uv sync --extra dev --extra llm
ollama pull qwen3:4b-instruct

OVA_OLLAMA_URL=http://127.0.0.1:11434 \
uv run pytest -m llm_model
```

The full browser server adds `--llm`; startup prewarms the model. Set
`OVA_EXPECT_LLM=1` in the browser E2E process to require a completed streamed
assistant response. See [Streaming LLM validation](llm-validation.md).

## Streaming TTS and playback gate

The default suite covers sentence segmentation, model acquisition integrity,
concurrent download locking, callback PCM conversion, non-finite samples,
cancel/recovery, WebSocket audio frames, and played-frame acknowledgements.
The optional real-model test executes Kokoro generation and cancellation:

```bash
uv sync --extra dev --extra tts
uv run ova tts download

OVA_TTS_MODEL_DIR=~/.cache/open-voice-agent/models/tts/kokoro-int8-multi-lang-v1_1 \
uv run pytest -m tts_model
```

The Chromium gate sets `OVA_EXPECT_TTS=1` and requires a non-zero played duration
and acknowledged sentence text. See [TTS and playback validation](tts-validation.md).

Multiple local model binaries can be compared against all endpoint profiles:

```bash
uv run ova vad compare sample.wav \
  --model official=/path/to/official.onnx \
  --model candidate=/path/to/candidate.onnx
```

The output includes model-positive frame coverage, selected audio duration,
extra context duration, segment boundaries, model checksum, and unsupported
profile parameters. The dynamic profile also reports final energy level, hit
counters, and every promotion reason.

A manifest with reviewed `speech_intervals_ms` can be benchmarked directly,
without constructing ASR, LLM, TTS, or an `AgentSession`:

```bash
uv run ova vad benchmark corpus/manifest.json \
  --model /path/to/silero_vad.onnx \
  --profile responsive \
  --output-dir reports/responsive
```

The command writes JSON, JUnit XML, and self-contained HTML. It records the
model path and SHA-256, endpoint profile, hardware, detected intervals,
inference time, coverage, false-positive duration, false starts, misses, onset,
and endpoint-delay percentiles. It refuses a manifest containing an unlabeled case;
use an explicit empty `speech_intervals_ms` array for a reviewed no-speech case.

See [Local VAD control corpus](vad-corpus.md) for the reproducible macOS-only
synthetic generator, current four-profile results, and the limits of that evidence.
