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

## Streaming 48kHz input normalization

The official sample was converted from 16kHz to 48kHz, split into intentionally
unaligned 1,379-byte chunks, then streamed through the normalizer back to the
model contract. Observed on the same Apple M3 Pro:

| Metric | Result |
|---|---:|
| Output | 1,875 frames / 960,000 samples / 60 seconds |
| Normalization time | 27.381ms |
| Normalization realtime factor | 0.000456 |
| Mean VAD probability difference vs direct 16kHz | 0.000489 |
| Maximum VAD probability difference | 0.038380 |
| Decisions at threshold 0.5 | 1,875 / 1,875 identical |
| Speech-positive frames | 1,452 direct / 1,452 normalized |

Synthetic DSP controls additionally verify duration preservation, at most two
PCM integer levels of chunk-boundary variance, 1kHz amplitude within 2%, more
than 40dB rejection for a 12kHz stop-band tone, stereo downmix, EOF padding,
and stream reset behavior. These tests validate implementation invariants; they
do not replace browser hardware or labeled speech testing.

### Device-format and endurance rerun

A separate streaming run used deliberately unaligned chunk sizes across 8kHz
mono, 16kHz mono, 44.1kHz mono, and 48kHz stereo. Every case produced the exact
expected 16kHz duration. The longest case processed 30 minutes of 48kHz stereo:

| Metric | Result |
|---|---:|
| Normalized samples | 28,800,000 expected / 28,800,000 actual |
| Sample drift | 0 |
| Complete VAD frames | 56,250 |
| Processing time | 2.061 seconds |
| Realtime factor | 0.001145 |
| Process maximum RSS | 39.64 MiB |

A fresh Mandarin system-voice sample with one second of leading and trailing
silence was also replayed as 48kHz PCM. Normal level, -24dB attenuation, and a
deterministic 0dB-SNR noise mix each produced one speech-start and one
speech-end event. This is a repeatable acoustic control, not a microphone or
human-labeled accuracy result.

## Current interpretation

This verifies model integrity, ONNX execution, stateful 32ms streaming,
negative controls, endpoint generation, and performance on one machine. The
official sample has no committed manual ground-truth labels, so these results
do not establish false-accept rate, false-reject rate, or endpoint accuracy.

Those quality claims require a separately licensed, labeled corpus covering
quiet speech, far-field speech, short utterances, keyboard noise, music,
overlapping speakers, changing background noise, and barge-in.

Once every manifest case has reviewed `speech_intervals_ms`, run a standalone
quality benchmark for any named profile:

```bash
uv run ova vad benchmark corpus/manifest.json \
  --profile responsive \
  --output-dir reports/responsive
```

Unlike `ova vad compare`, this command compares detected time intervals against
independent labels. It refuses missing labels instead of treating model output
as ground truth. The JUnit artifact proves successful execution; quality
regression thresholds are not yet gates and should be compared from JSON.

## Historical parameter comparison

Four evaluation-only endpoint profiles are available:

| Profile | Start | End | Minimum speech | Pre-roll | Energy gate |
|---|---|---|---:|---:|---|
| `responsive` | 160ms, ratio 0.6 | 640ms, ratio 0.0 | 320ms | 192ms | adaptive noise floor + 8dB |
| `historical-base` | 512ms, ratio 0.1 | effective 672ms, ratio 0.1 | effective 1024ms | effective 704ms | disabled |
| `historical-promoted` | 512ms, ratio 0.3 | effective 672ms, ratio 0.1 | effective 1024ms | effective 704ms | disabled |
| `historical-dynamic` | 512ms, ratio 0.1→0.3 after promotion | effective 672ms, ratio 0.1 | effective 1024ms | effective 704ms | energy levels only |

The historical millisecond values are represented at the actual 32ms frame
precision. The dynamic controller supports energy thresholds, two-hit
promotion, 320/1024ms continuous-loud triggers, 512ms minimum strong segments,
and probability threshold/ratio checks. DRC, noise injection, pre-roll in
strong-segment statistics, and remote overrides remain explicitly unsupported.

### Official 60-second sample

Using the official v6.2.1 model, all profiles selected all 1,452 frames where
the model probability was at least 0.5:

| Profile | Segments | Selected audio | Model-positive coverage | Extra context |
|---|---:|---:|---:|---:|
| `responsive` | 7 | 56,352ms | 100% | 9,888ms |
| `historical-base` | 7 | 57,984ms | 100% | 11,520ms |
| `historical-promoted` | 7 | 57,792ms | 100% | 11,328ms |
| `historical-dynamic` | 7 | 57,792ms | 100% | 11,328ms |

On this sample the historical profiles retained 1,440–1,632ms more audio than
the responsive profile without increasing model-positive frame coverage. The
dynamic profile promoted from level 0 to level 3, but produced the same output
as the static promoted profile because DRC was not present.

### Acoustic controls

The matrix was also executed with three model binaries and three profiles:

- 10 seconds all-zero silence;
- 10 seconds deterministic broadband noise at about -12dBFS peak;
- 10 seconds 440Hz tone at about -12dBFS peak;
- macOS `Tingting` synthesized Mandarin long and short utterances, each with
  one second of inserted silence before and after speech.

Silence, noise, and tone produced zero segments in all 36 model/profile
combinations. For the official model, speech results were:

| Scenario | Profile | Segment | Selected audio | Coverage | Extra context |
|---|---|---|---:|---:|---:|
| long utterance | `responsive` | 896–9,312ms | 8,416ms | 100% | 1,312ms |
| long utterance | `historical-base` | 352–9,280ms | 8,928ms | 100% | 1,824ms |
| long utterance | `historical-promoted` | 448–9,280ms | 8,832ms | 100% | 1,728ms |
| long utterance | `historical-dynamic` | 352–9,280ms | 8,928ms | 100% | 1,824ms |
| short “你好” | `responsive` | 864–2,112ms | 1,248ms | 100% | 768ms |
| short “你好” | `historical-base` | 320–2,080ms | 1,760ms | 100% | 1,280ms |
| short “你好” | `historical-promoted` | 416–2,144ms | 1,728ms | 100% | 1,248ms |
| short “你好” | `historical-dynamic` | 320–2,080ms | 1,760ms | 100% | 1,280ms |

These controls show behavior and regression differences, not human speech
accuracy. Synthesized speech and model probabilities are not a substitute for
manually labeled microphone recordings.

### Level-promotion stress cases

The official model and all four profiles were replayed against the Mandarin
long utterance attenuated by 12, 24, and 36dB, mixed with deterministic noise
at SNR 10, 0, and -5dB, and arranged as a loud utterance followed by a quiet
short utterance.

- all profiles selected one segment and covered 100% of model-positive frames
  at each fixed attenuation and noise level;
- dynamic promotion reached level 2 at -12dB and stayed at level 0 at -24 and
  -36dB;
- noisy speech promoted to level 3 at SNR 10, 0, and -5dB;
- dynamic output matched the base profile in these single-utterance cases,
  because promotion changes future start behavior rather than past audio;
- the loud-then-quiet stream promoted to level 3 but still matched the base
  profile's 10,432ms selected duration and 2,880ms extra context.

The controller therefore works and is observable, but this corpus shows no
detection benefit from promotion alone.

### DRC rejection experiment

The historical downward-expander behavior was executed locally as an
evaluation dependency, without copying it into this repository. Four threshold
and noise-weight levels were compared with raw input:

| Scenario | Raw model-positive frames | Level 0 | Level 1 | Level 2 | Level 3 |
|---|---:|---:|---:|---:|---:|
| speech attenuated 24dB | 223 | 163 | 0 | 0 | 0 |
| speech attenuated 36dB | 226 | 0 | 0 | 0 | 0 |
| speech at SNR 0dB | 215 | 215 | 212 | 212 | 214 |
| speech at SNR -5dB | 189 | 204 | 204 | 204 | 205 |
| short “你好” | 15 | 14 | 14 | 14 | 15 |

DRC improved model-positive frames in the -5dB noise case, but erased quiet
speech at the promoted thresholds. It is therefore rejected from the default
pipeline until a labeled corpus can tune or replace it safely.
