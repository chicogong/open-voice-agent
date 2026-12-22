# Knowledge Base & Long-Term Memory Architecture

`open-voice-agent` separates **read-heavy domain knowledge (RAG)** from **mutable cross-turn facts (Memory)** while keeping core imports zero-dependency (Python stdlib `sqlite3` + FTS5).

## 1. Two-Layer Design

| Layer | Module | Purpose | Update Path |
| :--- | :--- | :--- | :--- |
| **Knowledge Base (RAG)** | `knowledge.py` (`SqliteKnowledgeBase`, `HttpKnowledgeRetriever`) | Static docs, manuals, SOPs, FAQs | Incremental directory indexing (`mtime` tracking) or external HTTP RAG gateway |
| **Long-Term Memory** | `memory.py` (`SqliteMemoryStore`) | User preferences, budgets, deadlines, hotwords | Async `record_turn` after speech finishes, or explicit LLM tool calls |

## 2. Memory Provenance & Anti-Decay

Each `MemoryFact` stores:
- `source`: where the fact came from (`user`, `auto_extract`, `tool`).
- `confidence` (`0.0–1.0`): weights recall ranking alongside keyword overlap and profile/preference boosts.
- `expires_at` (optional TTL): expired facts are automatically skipped during `recall()` and `hotwords()`, preventing stale data from polluting future turns.

Existing SQLite files migrate non-destructively via `PRAGMA table_info` + `ALTER TABLE`.

## 3. Native Tool Calling

Agents can explicitly inspect and mutate memory/knowledge using:
- `build_memory_tools(memory)` → `remember_fact`, `recall_memory`, `forget_fact`
- `build_knowledge_tools(knowledge)` → `search_knowledge`

All tools return compact JSON strings suitable for voice-first LLMs with short spoken follow-ups and exact number preservation.

## 4. Why This Stack vs Alternatives

- **Zero core dependencies**: Unlike Pipecat or LiveKit, `import open_voice_agent` stays pure Python stdlib.
- **Provider-neutral & local-first**: Swap Ollama, any OpenAI-compatible vLLM endpoint, WebSocket ASR/TTS, or OpenAI Realtime without rewriting turn control.
- **Measured playout truth**: Tracks generated, sent, and acknowledged audio separately so interruptions never corrupt conversation history.
- **Bilingual simultaneous interpretation built in**: Incremental clause segmentation, debounced speculative pre-translation, and numeric exact-match verification.
