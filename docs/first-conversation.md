# First physical conversation in 15 minutes

This is the single recommended local path for a new developer. It is also the
acceptance contract for a candidate: automated tests, a fake microphone, and a
Web Audio acknowledgement are useful lower-layer evidence, but none proves a
physical microphone-to-speaker conversation.

For a 60-second software-only orientation, run `uv run ova browser --mock` and
use the bundled sample. That explicit mode downloads nothing, reads no
credentials, and contacts no provider. Its fixed transcript and synthetic PCM
are useful for learning the UI and verifying browser playback accounting, but
they do not satisfy any physical step or real-provider field in this guide.

## Fixed profile

| Component | Fixed value |
| --- | --- |
| Python | 3.10-3.13 |
| Host | `127.0.0.1:8765` (loopback only) |
| VAD | pinned Silero model |
| ASR | pinned X-ASR model |
| LLM | local Ollama, `qwen3:4b-instruct` |
| TTS | pinned Kokoro int8 model, speaker 30, speed 1.0 |

Record the computer model and memory size, but never its serial number, UUID,
account name, private paths, credentials, or unrelated audio/transcripts.

## Install once

```bash
uv sync --frozen --extra dev --extra browser --extra asr --extra llm --extra tts
uv run ova vad download
uv run ova asr download
uv run ova tts download
ollama pull qwen3:4b-instruct
ollama serve
```

The downloads above are cold-cache preparation and are not hidden from a cold
timing result. If dependencies and all four models already exist, declare the
run **hot-cache** before starting the clock.

## Timed run

Start a monotonic timer immediately before the first command below. Do not stop
it until the physical speaker has audibly finished the first complete answer.

```bash
uv run ova doctor
uv run ova start
```

Open <http://127.0.0.1:8765>, select **开始对话**, grant microphone
permission, ask a short non-private question, then pause. The result passes the
first-conversation gate only when the page shows the final transcript and the
named physical speaker audibly plays the complete answer within 15 minutes.

## Physical barge-in gate

1. Record the browser-selected physical microphone and operating-system input
   route, then the physical speaker/headphones and output route.
2. Ask for an answer long enough to still be playing after several seconds.
3. While that answer is audibly playing, say exactly **停一下** through the
   recorded physical microphone.
4. Confirm the old audio stops, the page reports the old turn as interrupted,
   and neither old text nor old audio resumes after the new turn begins.
5. Ask one final short question and confirm it completes cleanly.

Do not substitute a WAV fixture, virtual audio cable, browser fake-media flag,
headless browser, CI result, or Web Audio playback ACK for steps 1-5.

## Candidate identity and redacted report

Run these commands from the candidate checkout and copy their output into the
report:

```bash
git rev-parse HEAD
git branch --show-current
git describe --always --dirty
uv run ova info
shasum -a 256 uv.lock
```

Use this report shape. A standardized test phrase is allowed; do not save raw
microphone audio or private conversation text.

```text
candidate SHA/ref/version:
uv.lock SHA-256:
cache: cold | hot (declare before timing)
hardware: model / memory only
browser and version:
physical input: name / route / connection
physical output: name / route / connection
timer start / first complete audible answer / elapsed:
normal turn: transcript final / audible complete
barge-in: said "停一下" during audible playback at:
old turn after interruption: audio stopped / text did not resume / audio did not resume
recovery turn: clean completion
redacted log location:
known failures or unverified boundaries:
verdict: PASS | HOLD
```

The report is `PASS` only when every physical field is observed on the same
candidate identity. Otherwise keep the candidate `HOLD` and name the missing
observation.

The current evidence state and remaining human gate are recorded in
[Physical acceptance HOLD](evidence/physical-acceptance-hold.md).

## Reversible recovery

- Select **Stop listening**, then press `Ctrl+C` in the server terminal.
- Revoke this loopback page's microphone permission in the browser if desired.
- If port 8765 remains occupied, stop only the process started for this run.
- Run `uv run ova doctor` again; it must report the port available before a
  restart.
- Restart Ollama and then `uv run ova start`. Never expose the loopback server
  publicly; it has no authentication or TLS.
