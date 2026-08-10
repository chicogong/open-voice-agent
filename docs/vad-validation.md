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

## Historical parameter comparison

Three evaluation-only endpoint profiles are available:

| Profile | Start | End | Minimum speech | Pre-roll | Energy gate |
|---|---|---|---:|---:|---|
| `responsive` | 160ms, ratio 0.6 | 640ms, ratio 0.0 | 320ms | 192ms | adaptive noise floor + 8dB |
| `historical-base` | 512ms, ratio 0.1 | effective 672ms, ratio 0.1 | effective 1024ms | effective 704ms | disabled |
| `historical-promoted` | 512ms, ratio 0.3 | effective 672ms, ratio 0.1 | effective 1024ms | effective 704ms | disabled |

The historical millisecond values are represented at the actual 32ms frame
precision. DRC, noise injection, remote overrides, and the energy-promotion
controller are explicitly reported as unsupported; the comparison does not
pretend to reproduce their effect.

### Official 60-second sample

Using the official v6.2.1 model, all profiles selected all 1,452 frames where
the model probability was at least 0.5:

| Profile | Segments | Selected audio | Model-positive coverage | Extra context |
|---|---:|---:|---:|---:|
| `responsive` | 7 | 56,352ms | 100% | 9,888ms |
| `historical-base` | 7 | 57,984ms | 100% | 11,520ms |
| `historical-promoted` | 7 | 57,792ms | 100% | 11,328ms |

On this sample the historical profiles retained 1,440–1,632ms more audio than
the responsive profile without increasing model-positive frame coverage.

### Acoustic controls

The matrix was also executed with three model binaries and three profiles:

- 10 seconds all-zero silence;
- 10 seconds deterministic broadband noise at about -12dBFS peak;
- 10 seconds 440Hz tone at about -12dBFS peak;
- macOS `Tingting` synthesized Mandarin long and short utterances, each with
  one second of inserted silence before and after speech.

Silence, noise, and tone produced zero segments in all 27 model/profile
combinations. For the official model, speech results were:

| Scenario | Profile | Segment | Selected audio | Coverage | Extra context |
|---|---|---|---:|---:|---:|
| long utterance | `responsive` | 896–9,312ms | 8,416ms | 100% | 1,312ms |
| long utterance | `historical-base` | 352–9,280ms | 8,928ms | 100% | 1,824ms |
| long utterance | `historical-promoted` | 448–9,280ms | 8,832ms | 100% | 1,728ms |
| short “你好” | `responsive` | 864–2,112ms | 1,248ms | 100% | 768ms |
| short “你好” | `historical-base` | 320–2,080ms | 1,760ms | 100% | 1,280ms |
| short “你好” | `historical-promoted` | 416–2,144ms | 1,728ms | 100% | 1,248ms |

These controls show behavior and regression differences, not human speech
accuracy. Synthesized speech and model probabilities are not a substitute for
manually labeled microphone recordings.
