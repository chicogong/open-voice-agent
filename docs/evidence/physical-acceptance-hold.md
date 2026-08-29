# Physical acceptance HOLD

Status: **HOLD**. This report records only the evidence collected during local
candidate preparation. It is not proof of a physical voice conversation.

## Candidate identity

Resolve the candidate at reproduction time; the report intentionally does not
embed its own commit SHA:

```bash
git rev-parse HEAD
git branch --show-current
git describe --always --dirty
uv run ova info
shasum -a 256 uv.lock
```

A result belongs to this candidate only when the report records the output of
all five commands and the working tree is clean.

## Verified evidence

- On 2026-08-29 the deterministic suite passed 270 tests with 9 optional tests
  skipped and 90.34% branch-aware source coverage. Ruff, strict mypy,
  documentation links, and whitespace checks also passed.
- The Golden Run budget is now enforced around a worker process, so synchronous
  provider construction and model loading count toward the wall-clock limit. A
  one-second boundary check exited in one second, and the default boundary
  exited at 60 seconds without leaving a Golden Run worker alive.
- The deterministic interruption demo completed three interrupted turns and a
  clean fourth turn with zero stale events. The fast endurance harness completed
  100/100 ordered turns with no surviving named Session task.
- A 2026-08-26 development snapshot passed 264 deterministic tests with 9
  optional tests skipped and 90.60% branch-aware source coverage. Its fast
  single-session endurance harness also completed 100/100 ordered turns with no
  surviving named Session task.
- That earlier development snapshot completed a real local Golden Run from public-fixture audio -> X-ASR ->
  Ollama/Qwen3 -> Kokoro -> decodable PCM WAV. It generated, sent, and
  software-acknowledged all 3 audio frames. It is historical evidence, not a
  substitute for rerunning the current candidate.
- Chromium fake-media E2E passed against a freshly started full local server:
  microphone API, VAD, ASR, LLM, TTS, Web Audio scheduling, playback
  acknowledgement, stop, clear, responsive width, and browser error checks.
- The wheel and source distribution built successfully; the wheel imported as
  `0.1.0.dev0` in a fresh Python 3.12 virtual environment.
- The optional ffvoice layer passed 146 Python tests and 226 native C++ tests.
- Ruff, strict mypy over `src` and `examples`, JavaScript syntax, documentation
  links, and whitespace checks passed during candidate preparation.

## Candidate blockers

- The 2026-08-29 `ova doctor` preflight is not ready: the local Silero VAD and
  Kokoro TTS caches are absent, and the local Ollama service is not reachable.
  The current candidate therefore has no passing warm-cache Golden Run; the
  60-second attempt correctly remained `HOLD` instead of overrunning its budget.
- The candidate branch exists only locally and has not passed a remote review or
  CI run as one immutable candidate identity.
- The 30-minute wall-clock endurance command has not been run for an exact,
  clean candidate identity.
- Physical input and output devices are visible to the operating system, but
  opening them and recording ambient audio still requires explicit human
  participation and consent.

## Not verified

- No 15-minute measurement from the first command to a complete answer heard
  through a physical speaker was performed.
- No browser-selected physical microphone and speaker route was recorded in an
  accepted candidate report.
- No physical microphone -> ASR -> LLM -> TTS -> physical speaker conversation
  was performed.
- No person said **停一下** during audible playback, so physical cessation and
  non-resumption of the old text/audio remain unverified.

Fake media, CI, model tests, and Web Audio acknowledgements cannot upgrade any
of these items to PASS.

## Manual rerun gate

An authorized person must follow
[First physical conversation in 15 minutes](../first-conversation.md):

1. Record the five candidate identity commands above and confirm a clean tree.
2. Declare cold or hot cache before starting the timer.
3. Complete a fresh installation or equivalent clean consumer path.
4. Run the 30-minute endurance gate, `uv run ova doctor`, start Ollama, then run
   `uv run ova start`.
5. Record the selected physical microphone and speaker names and routes.
6. Hear one complete answer within 15 minutes.
7. During another audible answer, say **停一下** and confirm that the old audio
   stops and neither old text nor old audio resumes.
8. Confirm one later turn completes cleanly and record only redacted evidence.

Keep the verdict HOLD until every step passes on the same recorded candidate
identity. If the server or audio route fails, stop the local process, revoke the
page microphone permission if desired, rerun `ova doctor`, and retry; do not
expose the loopback service publicly.
