# Browser Input Validation

## Current verdict

The local browser-to-VAD path is executable and passed automated Chromium E2E
with the real Silero v6.2.1 ONNX model. It is a diagnostics transport, not yet a
production WebSocket deployment.

```text
Chromium getUserMedia
  → AudioWorklet Float32-to-PCM16
  → same-origin binary WebSocket
  → stateful device-rate-to-16kHz normalization
  → 512-sample Silero frames
  → VAD pre-roll and utterance boundary
  → X-ASR streaming partial/final transcript
  → cancellable Ollama/Qwen3 streaming response
  → visible browser metrics, transcript, response, and event tape
```

## Automated evidence

Observed on 2026-08-10 with headless Chromium and the pinned official 60-second
Silero WAV converted to a 48kHz fake microphone source:

| Check | Result |
|---|---:|
| Browser E2E | passed |
| Five consecutive reruns | 5 / 5 passed |
| Browser-provided `AudioContext` rate | 44,100Hz |
| First `speech_start` | approximately 0.13 seconds |
| First `speech_end` | observed in E2E |
| JavaScript console errors | 0 |
| Unhandled page errors | 0 |
| Stop/flush handshake | passed |
| Real local ASR partial/final | passed |
| Real local LLM streamed final answer | passed |

The 44.1kHz result matters: the source WAV was 48kHz, but browser audio hardware
abstraction selected 44.1kHz. The handshake reported the actual rate and the
server normalized it correctly instead of assuming the source-file rate.

The 2026-08-10 ASR-to-LLM rerun used a macOS Mandarin synthetic control with
three seconds of trailing silence. The final transcript was
`你好，这是开放语音助手的对比语音识别测试，请简单介绍一下你自己`, and
Qwen3 4B Instruct produced a complete visible response. Chromium loops fake
microphone files, so trailing silence is a required fixture property; without
it, VAD correctly remains in `speaking` across the file boundary.

The protocol suite separately verifies:

- same-origin HTML, JavaScript, worklet, health route, and WebSocket delivery;
- first-message ordering and duplicate initialization rejection;
- sample-rate, channel, and PCM-width validation;
- binary audio before initialization and after stop;
- a 256KiB per-message limit and browser send-buffer backpressure;
- cross-origin browser WebSocket rejection;
- deterministic `speech_start`, `speech_end`, levels, duration, and final totals.
- VAD pre-roll delivery, replaceable partial text, and one final transcript per
  completed utterance.

## Run locally

```bash
uv sync --extra browser --extra asr --extra llm
uv run ova vad download
uv run ova asr download
ollama pull qwen3:4b-instruct
uv run ova browser --asr --llm
```

Open `http://127.0.0.1:8765`, select **开始监听**, grant microphone
permission, speak, pause, and confirm that the event tape contains both a start
and an end event. Audio stays on the machine because the default server binds
only to loopback.

## Not yet proven

- physical microphone quality across built-in, USB, Bluetooth, and mobile
  devices has not been automated; granting real microphone permission and
  recording ambient audio remains a user-controlled action;
- packet delay, reconnect, tab suspension, device switching, and long-running
  browser clock drift still require dedicated scenarios;
- the local server has no authentication or TLS and must not be exposed on a
  public interface;
- ASR and text LLM output are connected; TTS, playback, and playback ACK are not
  yet connected to the browser transport.
