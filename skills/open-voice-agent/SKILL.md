---
name: open-voice-agent
description: Operate Open Voice Agent (`ova`) to run local-first low-latency voice conversations, simultaneous interpretation with pre-translation, local RAG/memory tools, and reproducible latency/accuracy benchmarks.
---

# Open Voice Agent Skill

Zero-core-dependency, provider-neutral realtime voice agent runtime with Silero VAD, SmartTurn semantic EOT, streaming ASR/LLM/TTS, MCP tool bridge, persistent memory, and simultaneous interpretation.

## Quick Commands

```bash
# Check environment & launch recommended local stack
ova doctor
ova browser --mock                                  # zero-model UI/protocol check
ova browser --mock --ui-demo                        # open with ?ui=studio|minimal|broadcast

# Simultaneous interpretation (zh-CN -> en-US with speculative pre-translation)
ova interpret "我们今天把语音延迟压到了 350 毫秒。" --source-lang zh-CN --target-lang en-US --llm-base-url http://127.0.0.1:8000/v1 --llm-model Qwen/Qwen3-4B-Instruct-2507

# Local SQLite FTS5 knowledge base & persistent memory
ova kb index ./docs --db ./kb.sqlite
ova kb search "VAD endpointing" --db ./kb.sqlite --top-k 3
ova memory add budget "1280万元" --db ./memory.sqlite --category fact
ova memory list --db ./memory.sqlite
ova memory forget budget --db ./memory.sqlite

# Benchmarks & privacy audit
ova bench --suite barge-in-800ms --runs 3
python3 scripts/audit_privacy.py
```

## Safety Boundaries

- Never commit personal paths (`/Users/...`), internal hostnames, private IPs, or API keys.
- Run `python3 scripts/audit_privacy.py` and `pytest --cov=open_voice_agent --cov-branch --cov-fail-under=90` before opening a PR.
- Keep base imports zero-dependency (`import open_voice_agent` must never load `numpy` or `aiohttp`).
