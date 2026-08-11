# Roadmap

## v0.1 — Correct Turns

- [x] typed runtime events;
- [x] session and round lifecycle;
- [x] scoped cancellation;
- [x] stale-event isolation;
- [x] FakeASR, FakeLLM, and FakeTTS;
- [x] playback ledger;
- [x] deterministic interruption tests.

Demo: `uv run ova demo` injects delay, interrupts three consecutive rounds, then
completes a fourth round without cross-round text or audio.

## v0.2 — Adaptive Conversation

- [x] canonical PCM frame contract;
- [x] pinned Silero VAD ONNX adapter;
- [x] adaptive noise floor, separate start/end thresholds, hysteresis and pre-roll;
- [x] streaming PCM16 mono/stereo normalization and 48kHz-to-16kHz resampling;
- [x] local browser microphone, AudioWorklet, WebSocket, and live VAD diagnostics;
- [ ] labeled noisy-speech replay corpus and threshold calibration;
- [x] first real local streaming ASR adapter and browser partial/final transcript;
- [x] first real streaming LLM adapter, warmup, browser output, and barge-in cancellation;
- [x] first real streaming TTS adapter;
- [x] browser Web Audio playback and per-frame acknowledgements;
- [x] per-turn monotonic latency timeline through browser playback acknowledgement;
- replay corpus and repeatable percentile benchmark reports.

## v0.3 — Provider and Eval Kit

- provider contract SDK;
- at least two ASR, LLM, and TTS choices;
- JSON, JUnit, and HTML evaluation reports;
- fault injection, concurrency, and endurance tests;
- experimental WebRTC transport.

## v0.4 — Agentic Voice

- tools and MCP;
- tool cancellation and confirmation;
- semantic end-of-utterance detection;
- translation preview/final correction;
- configurable conversation policy.

## v1.0 entry criteria

- stable event protocol and Python public API;
- production-ready WebSocket transport;
- documented latency and quality baselines;
- complete license and test-data provenance;
- one non-demo application validated under sustained use.
