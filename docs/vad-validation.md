# VAD Validation

## Pinned model

- project: [Silero VAD](https://github.com/snakers4/silero-vad);
- release: [v6.2.1](https://github.com/snakers4/silero-vad/releases/tag/v6.2.1);
- runtime: ONNX Runtime CPU, without Torch or Torchaudio;
- model: `src/silero_vad/data/silero_vad.onnx` from the release tag;
- model SHA-256: `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`;
- license: MIT.

The model is downloaded into a user cache and verified before loading. It is
not committed to this repository.

## Reproduce

```bash
uv sync --extra dev --extra vad
uv run ova vad download

curl -L --fail \
  -o /tmp/open-voice-agent-vad-test.wav \
  https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/tests/data/test.wav

shasum -a 256 /tmp/open-voice-agent-vad-test.wav
uv run ova vad validate /tmp/open-voice-agent-vad-test.wav
```

Expected sample SHA-256:
`89f17d9c94c4b31eb320f424628bcbc920abaddbee6e2760fd868bfb1d9a2e47`.

To execute the model-backed pytest gate, pass the verified model and sample:

```bash
OVA_SILERO_MODEL=/path/to/silero_vad.onnx \
OVA_VAD_SAMPLE=/tmp/open-voice-agent-vad-test.wav \
uv run pytest -m model
```

## Baseline result

Observed on 2026-08-10 using an Apple M3 Pro, Python 3.11.11, ONNX Runtime
1.28.0, and the official 60-second mono PCM16/16kHz sample:

| Metric | Result |
|---|---:|
| Frames | 1,875 |
| Inference time | 212.730ms |
| Realtime factor | 0.003545 |
| Probability min / p50 / p95 / max | 0.00132 / 0.99967 / 0.99999 / 1.00000 |
| Frames at probability >= 0.5 | 1,452 |
| Endpoint segments | 7 |

The model gate also passed an all-zero silence frame and 100 deterministic
broadband-noise frames; neither crossed the 0.5 speech threshold.

## Current interpretation

This verifies model integrity, ONNX execution, stateful 32ms streaming,
negative controls, endpoint generation, and performance on one machine. The
official sample has no committed manual ground-truth labels, so these results
do not establish false-accept rate, false-reject rate, or endpoint accuracy.

Those quality claims require a separately licensed, labeled corpus covering
quiet speech, far-field speech, short utterances, keyboard noise, music,
overlapping speakers, changing background noise, and barge-in.
