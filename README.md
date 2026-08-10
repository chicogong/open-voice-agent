# Open Voice Agent

An open, provider-neutral runtime for natural realtime voice agents.

Open Voice Agent focuses on the parts that make a voice conversation correct and natural: turn-taking, scoped interruption, playback consistency, adaptive VAD, and measurable end-to-end latency.

## Project boundaries

- No TRTC dependency.
- No `ffvoice-engine` dependency.
- No partner-owned code, credentials, infrastructure, data, branding, or release identity.
- The former `trtc-ai` project is used only to derive clean-room behavior requirements and test scenarios.
- ASR, LLM, TTS, and transport implementations are replaceable adapters.

## Current status

`v0.1 Correct Turns` is under development. The first milestone deliberately uses fake providers so session, round, interruption, and stale-event behavior can be tested without API keys or network access.

```bash
uv sync --extra dev
uv run pytest --cov
uv run ruff check .
uv run mypy
uv run ova info
```

## Documentation

- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Testing strategy](docs/testing.md)
- [Existing resources and clean-room boundary](docs/resources.md)

## Why another project?

Most voice demos connect ASR, LLM, and TTS. Open Voice Agent starts one layer lower: it defines what a round means, which work an interruption cancels, which late events must be rejected, and how generated output differs from audio the user actually heard.

## License

MIT

