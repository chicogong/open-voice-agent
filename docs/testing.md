# Testing Strategy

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

Latency targets are provisional until a reproducible real-provider baseline exists. Measurements must distinguish VAD endpoint, ASR final, LLM first token, first sentence, TTS first audio, server send, and client playback acknowledgement.

## Automated v0.1 scenarios

The unit suite currently proves normal completion, interruption during ASR,
three consecutive interruptions followed by clean completion, rejection of a
late TTS frame, generated/sent/played accounting, idempotent playback ACK,
empty ASR output, LLM failure, external task cancellation, and session close.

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
