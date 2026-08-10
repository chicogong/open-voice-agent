# Streaming LLM Validation

## Decision

The first real LLM adapter targets Ollama's local HTTP streaming API and keeps
the runtime-facing contract provider-neutral. The default model is
`qwen3:4b-instruct`, not the reasoning-oriented `qwen3:4b` tag.

- Ollama version tested: 0.32.6
- model ID: `0edcdef34593`
- model size: 2.5 GB
- model license reported by Ollama: Apache-2.0
- machine: Apple M3 Pro, 36 GB unified memory
- API: `POST /api/chat`, newline-delimited streaming JSON

The server is loopback by default. `ova browser --llm` performs a one-token
warmup before accepting browser traffic and requests a ten-minute keep-alive,
so model loading is not charged to the first conversational turn.

## Measured results

Observed on 2026-08-10 with `OLLAMA_FLASH_ATTENTION=1` and an int8 KV cache:

| Scenario | First text | Total | Generation | Result |
|---|---:|---:|---:|---|
| cold `qwen3:4b-instruct`, short Chinese fact | 13,758.7 ms | 14,980.7 ms | 23.73 tok/s | correct one-sentence answer |
| warm `qwen3:4b-instruct`, two-character answer | 336.2 ms | 370.6 ms | 58.60 tok/s | `你好` |
| cancel long generation | 226.4 ms | — | — | client response closed after first text |
| first text after cancellation | 200.8 ms | — | — | `下一轮正常`; no stale text |

The generic `qwen3:4b` control was rejected as the voice default. Even with
`think: false` and `/no_think`, its first 80 generated tokens were reasoning
rather than answer text. Warm first-token latency was 138–149 ms and throughput
about 35 tok/s, but time-to-useful-answer failed the voice requirement.

## Automated gates

The default suite uses a local fake NDJSON server to cover chunk ordering,
metrics, HTTP failure, malformed JSON, invalid content, warmup, provider errors,
and turn cancellation. The optional real-model test checks non-empty streaming,
useful Chinese output, metrics, and a five-second warm first-text ceiling.

```bash
uv sync --extra dev --extra llm
ollama serve
ollama pull qwen3:4b-instruct

uv run ova llm validate '只回答两个字：你好'

OVA_OLLAMA_URL=http://127.0.0.1:11434 \
OVA_LLM_MODEL=qwen3:4b-instruct \
uv run pytest -m llm_model
```

These results prove the local adapter and tested machine, not universal latency,
conversation quality, long-context quality, concurrency, or production capacity.

## Sources

- [Ollama streaming API](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [Qwen3 4B Instruct model page](https://ollama.com/library/qwen3%3A4b-instruct)
- [llama.cpp server and runtime](https://github.com/ggml-org/llama.cpp)
