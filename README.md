# Open Voice Agent

An open, provider-neutral runtime for natural realtime voice agents.

Open Voice Agent focuses on the parts that make a voice conversation correct and natural: turn-taking, scoped interruption, playback consistency, adaptive VAD, and measurable end-to-end latency.

## Current status

The `v0.1 Correct Turns` runtime is implemented with deterministic providers.
`v0.2 Adaptive Conversation` has started with a pinned Silero ONNX adapter,
streaming 48kHz input normalization, canonical PCM frames, adaptive endpoint
policy, local true-streaming Chinese/English ASR, and model-backed browser tests.
The browser path also streams final ASR text into a cancellable local Ollama
adapter and rejects output from an interrupted turn.

```bash
uv sync --extra dev
uv run pytest --cov
uv run ruff check .
uv run mypy
uv run ova info
uv run ova demo
uv sync --extra vad
uv run ova vad download
uv run ova vad compare /path/to/pcm16-16k.wav
uv sync --extra browser
uv run ova browser
uv sync --extra browser --extra asr
uv run ova asr download
uv run ova browser --asr
uv sync --extra browser --extra asr --extra llm
ollama pull qwen3:4b-instruct
uv run ova browser --asr --llm
uv sync --extra browser --extra asr --extra llm --extra tts
uv run ova tts download
uv run ova browser --asr --llm --tts
```

The demo interrupts three consecutive rounds, completes a fourth, acknowledges
its audio, and prints a machine-readable isolation summary.

## Documentation

- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Testing strategy](docs/testing.md)
- [VAD validation](docs/vad-validation.md)
- [Browser input validation](docs/browser-validation.md)
- [Streaming ASR validation](docs/asr-validation.md)
- [Streaming LLM validation](docs/llm-validation.md)
- [Streaming TTS and playback validation](docs/tts-validation.md)
- [Turn latency validation](docs/latency-validation.md)
- [Provider candidates](docs/resources.md)
- [Open-source landscape](docs/open-source-landscape.md)

## Why another project?

Most voice demos connect ASR, LLM, and TTS. Open Voice Agent starts one layer lower: it defines what a round means, which work an interruption cancels, which late events must be rejected, and how generated output differs from audio the user actually heard.

## License

MIT
