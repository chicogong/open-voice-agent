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

- The non-listening unit run passed 216 tests. It excluded the two suites whose
  tests create loopback listeners: `test_browser_transport.py` and
  `test_llm_ollama.py`.
- The cached real-model run for Silero VAD and Kokoro TTS passed 3 tests. Three
  speech-sample-dependent tests were skipped because no sample path was
  supplied. This proves model execution only, not microphone or speaker use.
- Ruff, strict mypy over `src` and `examples`, and the documentation link check
  passed during candidate preparation.

## Environment blockers

- The execution environment rejected loopback listener creation with
  `PermissionError: operation not permitted`. Thirteen browser-transport and
  Ollama tests reached this same environment boundary, so no local browser
  cascade or Ollama listener was started.
- The isolated build could not resolve the locally absent Hatchling build
  backend while external dependency access was disabled. A clean consumer
  install of this candidate was therefore not completed. A pre-existing wheel
  was not accepted as evidence because it predates the candidate.

## Not verified

- No 15-minute measurement from the first command to a complete answer heard
  through a physical speaker was performed.
- No physical microphone or speaker name and route was observed.
- No physical microphone -> ASR -> LLM -> TTS -> physical speaker conversation
  was performed.
- No person said **停一下** during audible playback, so physical cessation and
  non-resumption of the old text/audio remain unverified.

Fake media, CI, model tests, and Web Audio acknowledgements cannot upgrade any
of these items to PASS.

## Manual rerun gate

An authorized person must use an environment that permits loopback listeners
and follow [First physical conversation in 15 minutes](../first-conversation.md):

1. Record the five candidate identity commands above and confirm a clean tree.
2. Declare cold or hot cache before starting the timer.
3. Complete a fresh installation or equivalent clean consumer path.
4. Run `uv run ova doctor`, start Ollama, then run `uv run ova start`.
5. Record the selected physical microphone and speaker names and routes.
6. Hear one complete answer within 15 minutes.
7. During another audible answer, say **停一下** and confirm that the old audio
   stops and neither old text nor old audio resumes.
8. Confirm one later turn completes cleanly and record only redacted evidence.

Keep the verdict HOLD until every step passes on the same recorded candidate
identity. If the server or audio route fails, stop the local process, revoke the
page microphone permission if desired, rerun `ova doctor`, and retry; do not
expose the loopback service publicly.
