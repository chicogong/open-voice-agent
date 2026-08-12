# Contributing

Open Voice Agent accepts changes that keep turn semantics understandable,
testable, and provider-neutral. A larger integration count is not a substitute
for correct cancellation, playback accounting, or reproducible evidence.

## Development setup

```bash
uv sync --frozen --extra dev --extra test
uv run ova info
```

This installs the deterministic test boundary used by CI. Add `browser`, `asr`,
`llm`, `tts`, or `e2e` only for the corresponding opt-in validation layer.

Run the same quality commands as CI before pushing:

```bash
uv lock --check
uv run ruff check src tests scripts examples
uv run python scripts/check_docs.py
uv run mypy --no-incremental src examples
uv run pytest --cov=open_voice_agent --cov-report=term-missing --cov-branch
uv build
```

Model and browser tests are opt-in because they require local artifacts and
runtimes. Follow [Testing](docs/testing.md) for their environment variables and
acceptance boundaries.

## Source ownership

| Area | Responsibility |
| --- | --- |
| `runtime/` | provider-neutral lifecycle, cancellation, playback, events, metrics |
| `audio/` | transport-independent format normalization |
| `vad/` | acoustic inference, endpoint policy, replay and calibration |
| `asr/`, `llm/`, `tts/` | stage contracts, adapters, model stores, focused validation |
| `transport/` | connection, framing, backpressure, wire validation, client identity |
| `browser/` | diagnostics UI only; no conversation authority |
| `testing/` | deterministic reusable fakes, never production defaults |

If a component coordinates more than one provider stage, it belongs in the
session/runtime layer rather than under one provider package.

## Engineering rules

1. Use monotonic clocks for durations; wall time is metadata only.
2. Keep recurrent model and resampler state scoped to one continuous stream.
3. Keep turn cancellation separate from session/transport shutdown.
4. Never describe generated or sent audio as played without a client acknowledgement.
5. Reject stale provider output at the session boundary.
6. Keep provider dependencies optional and out of the base installation.
7. Pin downloadable model artifacts and verify checksums before loading.
8. Do not put credentials, recorded personal audio, or proprietary test data in fixtures.
9. New public symbols, protocol fields, and CLI flags require documentation and tests.
10. Update both README languages when user-facing setup or capability claims change.
11. Declare warmup and async close only when the adapter implements and tests those hooks.
12. A session may close a provider only when construction explicitly transferred ownership.

## Provider adapter checklist

Every provider contribution must include:

- a typed contract or conformance with an existing one;
- streaming output behavior and ordering tests;
- cancellation and close tests, including a slow request;
- warmup behavior and first-output latency evidence;
- failure mapping that preserves the correct stage;
- concurrency/state-isolation tests when the implementation is stateful;
- model/package version and license provenance;
- an optional real-provider marker, never a mandatory network test in the default suite.

Provider-specific retries must not replay non-idempotent output into a live turn.

## VAD and turn-policy changes

Do not tune thresholds from one recording. A behavior change needs labeled replay
cases for at least clean speech, quiet speech, noise-only, short speech, trailing
silence, and barge-in. Report false start, miss, endpoint delay, and selected
audio coverage separately.

Acoustic VAD, semantic completion, and interruption policy are distinct layers.
A change in one must not silently redefine the others.

## Protocol changes

Update [Protocol](docs/protocol.md), server validation, browser handling, and
contract tests together. Protocol v1 is implemented but not compatibility-frozen,
so client and server still ship as one unit. Once compatibility is frozen,
incompatible changes require a new negotiated version and migration notes.

## Test evidence language

- **Unit passed** means deterministic source behavior passed.
- **Model passed** means the named local model executed with recorded provenance.
- **Browser E2E passed** means Chromium exercised the software playback path.
- **Device validated** requires a named physical input/output setup.
- **Production ready** additionally requires authentication, deployment,
  concurrency, endurance, observability, and rollback evidence.

Do not collapse these claims into “fully tested.”

## Documentation and languages

English technical documents are currently canonical. `README.md` and
`README.zh-CN.md` are maintained together as equal entrypoints. If translated
text disagrees with an executable command or contract test, code and test
behavior wins and both documents must be corrected.

## Pull request scope

Prefer one behavior or contract per change. A good description states:

- the user-visible or developer-visible outcome;
- the ownership boundary changed;
- failure and cancellation behavior;
- tests actually executed;
- anything not validated.

### Commit messages

Use an imperative, outcome-focused subject, normally under 72 characters:

```text
add typed session configuration
reject stale playback acknowledgements
document physical-device evidence gate
```

Keep independently reviewable behavior, evaluation data, and infrastructure in
separate commits. Fold immediate fixups into their owning commit before review
when doing so does not erase useful investigation history. Never combine
unrelated formatting or generated local artifacts with a behavior change.

### Definition of done

A change is ready for review only when all applicable items are true:

- ownership, cancellation, failure, and compatibility behavior are explicit;
- deterministic tests cover the success path and the important failure path;
- the CI-equivalent lint, type, coverage, and build commands pass;
- optional model, browser, device, or network evidence is reported separately;
- public API, protocol, CLI, setup, or capability changes update documentation;
- user-facing README changes update English and Simplified Chinese together;
- model and corpus changes include version, checksum, license, provenance, and privacy decisions;
- the PR says what was not tested and does not overstate synthetic or headless evidence.
