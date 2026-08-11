# Turn latency validation

## Verdict

The browser pipeline emits a provider-neutral monotonic timeline for every LLM
turn. Unit tests cover exact duration calculations, first-observation semantics,
slow-generation cancellation, disconnect cleanup, browser playback start, and
playback completion. The real Chromium gate requires visible ASR, LLM, TTS, and
playback latency values when `OVA_EXPECT_TTS=1`.

## Milestones

Each `latency` protocol message contains all milestones observed so far and the
durations that can be calculated from them:

| Duration | Start | End |
| --- | --- | --- |
| `speech_ms` | VAD speech start observed by server | VAD speech end observed by server |
| `asr_finalize_ms` | speech end | final transcript |
| `llm_ttft_ms` | final transcript | first non-empty LLM chunk |
| `llm_first_sentence_ms` | final transcript | first sentence boundary sent to TTS |
| `tts_first_audio_ms` | first sentence | first TTS PCM frame |
| `server_first_audio_ms` | speech end | first PCM frame sent by server |
| `playback_start_ms` | speech end | server receives browser scheduled-start callback |
| `playback_end_ms` | speech end | server receives first frame `ended` acknowledgement |

Milestones use the server monotonic clock and are first-write-wins. This avoids
wall-clock jumps and prevents later frames from overwriting first-audio data.
Browser events are timestamped when their control message reaches the server,
so they include browser scheduling and WebSocket return-path cost.

## Important boundary

`playback_first_started` means the Web Audio source reached its scheduled start
time and the browser callback was delivered. It is not proof that sound reached
the listener's ears. Physical output latency requires loopback hardware or an
acoustic measurement rig. `playback_first_ended` is likewise a browser playback
completion acknowledgement, not human-listening confirmation.

## Reproduce

```bash
uv run pytest tests/unit/test_latency.py tests/unit/test_llm_coordinator.py \
  tests/unit/test_browser_transport.py -q
```

For the real model-backed Chromium gate, follow
[Browser input validation](browser-validation.md) and set
`OVA_EXPECT_ASR=1`, `OVA_EXPECT_LLM=1`, and `OVA_EXPECT_TTS=1`.

The UI reports the current turn's ASR finalization, LLM first-token, TTS
first-audio, and browser scheduled-start durations. Raw milestone messages
remain available on the WebSocket for benchmark capture.

## Current local observation

One warm run on 2026-08-11 used the real cached Silero, X-ASR, Qwen3 4B
Instruct, and Kokoro int8 models with Chromium fake-microphone input:

| Measurement | Observed |
| --- | ---: |
| ASR finalize after VAD end | 0.055 ms |
| LLM first text after ASR final | 223.606 ms |
| First sentence after ASR final | 282.836 ms |
| TTS first PCM after first sentence | 964.302 ms |
| Server first audio after VAD end | 1250.976 ms |
| Browser scheduled start after VAD end | 1280.194 ms |
| First audio frame ended after VAD end | 2339.402 ms |

This is execution evidence, not a percentile benchmark. The fake input's
detected speech interval was 7526.679 ms, and model warmth, answer wording,
speaker, hardware load, and sentence length all affect the result.

After streaming ASR moved into `AgentSession`, a second full Chromium run on
the same date reported the UI-rounded measurements below. The fixture was a
two-second Mandarin WAV followed by twelve seconds of silence.

| Measurement | Observed |
| --- | ---: |
| ASR finalize after VAD end | 15 ms |
| LLM first text after ASR final | 264 ms |
| TTS first PCM after first sentence | 1081 ms |
| Browser scheduled start after VAD end | 1676 ms |

These are single warm-run observations, not P50/P95 claims.
