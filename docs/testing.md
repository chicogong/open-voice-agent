# Testing Strategy

## Test layers

1. Unit: lifecycle, cancellation, VAD policy, sentence streaming and playback accounting.
2. Provider contract: partial/final, chunks, EOF, timeout, cancellation and error normalization against fake servers.
3. Replay: deterministic PCM recordings and expected event sequences.
4. Real-provider smoke: isolated by provider and disabled by default.
5. Browser E2E: microphone input, subtitles, audio playback, acknowledgement and reconnect.
6. Load/endurance: fake providers for high concurrency; cost-controlled real-provider runs.
7. Quality: CER/WER, task success, tool accuracy and listening evaluation.
8. Chaos: timeout, 429, 5xx, half-close, slow consumer and late callback.

## P0 scenarios

- normal round;
- interrupt while transcribing, thinking and speaking;
- repeated interruption followed by a successful round;
- late LLM/TTS event from an interrupted round;
- provider returns empty output or fails mid-stream;
- client disconnects during playback;
- sent audio is not acknowledged as played;
- session shutdown with a stuck provider task.

## Initial gates

- core statement coverage >= 90%;
- round/cancellation/playback branch coverage >= 85%;
- zero stale non-fade audio frames after interruption;
- fake-provider 50-session test for 10 minutes without task growth;
- 30-minute/100-round endurance test without cross-round events.

Latency targets are provisional until a reproducible real-provider baseline exists. Measurements must distinguish VAD endpoint, ASR final, LLM first token, first sentence, TTS first audio, server send, and client playback acknowledgement.

