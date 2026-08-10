# Roadmap

## v0.1 — Correct Turns

- typed runtime events;
- session and round lifecycle;
- scoped cancellation;
- stale-event isolation;
- FakeASR, FakeLLM, and FakeTTS;
- playback ledger;
- deterministic interruption tests.

Demo: inject delays into fake LLM/TTS, interrupt three consecutive rounds, then complete a fourth round without stale text or audio.

## v0.2 — Adaptive Conversation

- PCM frame contract and normalization;
- Silero VAD adapter;
- adaptive noise floor, separate start/end thresholds, hysteresis and pre-roll;
- first real ASR/LLM/TTS adapters;
- browser playback acknowledgements;
- replay corpus and end-to-end latency timeline.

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

