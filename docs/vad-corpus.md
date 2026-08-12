# Local VAD Control Corpus

The repository includes a macOS-only generator for a local synthetic control
corpus. It commits no generated voice, recording, or benchmark artifact.

```bash
corpus_dir="$(mktemp -d /tmp/ova-local-vad-corpus.XXXXXX)"
uv run python scripts/build_local_vad_corpus.py "$corpus_dir"
uv run ova replay check "$corpus_dir/manifest.json"

for profile in responsive historical-base historical-promoted historical-dynamic; do
  uv run ova vad benchmark "$corpus_dir/manifest.json" \
    --profile "$profile" \
    --output-dir "$corpus_dir/reports/$profile"
done
```

The generator uses installed macOS `Tingting` and `Samantha` voices, trims their
outer silence, then places the resulting PCM at a known offset. Fixed-seed PCM
transforms produce nine cases:

- clean Mandarin and English;
- short Mandarin and a short backchannel;
- attenuated quiet Mandarin;
- deterministic broadband-noise mixing;
- attenuated speech with deterministic echo taps as a simulated far-field control;
- silence and deterministic broadband-noise negative controls.

Every generated file is marked `private`, `local-only`, and not redistributable.
The interval labels are construction truth for synthetic controls, not human
annotation. The generated corpus is useful for detecting implementation and
parameter regressions, but it does not prove performance on microphones,
speakers, rooms, echo cancellation, overlapping people, accents, or real noise.

## Baseline on 2026-08-12

Environment: Apple M3 Pro, pinned Silero v6.2.1 ONNX SHA-256
`1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`, nine
locally generated cases, seven reference speech intervals.

| Profile | Coverage | False starts | Misses | False-positive audio | Onset P50/P95 | Endpoint P50/P95 |
|---|---:|---:|---:|---:|---:|---:|
| `responsive` | 100% | 0 | 0 | 5,675ms | -112/-112ms | 696/728ms |
| `historical-base` | 100% | 0 | 0 | 7,723ms | -400/-400ms | 696/871ms |
| `historical-promoted` | 100% | 0 | 0 | 7,819ms | -400/-400ms | 696/903ms |
| `historical-dynamic` | 100% | 0 | 0 | 7,723ms | -400/-400ms | 696/871ms |

Negative onset means the returned segment includes pre-roll before the reference
speech boundary. Positive endpoint delay means trailing audio remains selected
after the reference boundary.

On these controls, the current `responsive` profile preserves the same coverage
and negative-control behavior while selecting 2,048ms less non-reference audio
than `historical-base` and `historical-dynamic`. The dynamic profile is identical
to `historical-base`; there is no evidence here to make it the default. This is
a control-corpus result, not a general VAD quality conclusion.

## Next evidence gate

Before changing the default profile, add consented and human-reviewed device
recordings for near field, far field, quiet speech, keyboard noise, music,
speaker echo, backchannel, deliberate barge-in, and changing device routes. Keep
private WAV files outside Git and reference them from a local manifest with
`classification: "private"` and `redistribution_allowed: false`.
