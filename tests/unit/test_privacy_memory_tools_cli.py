"""Unit tests for memory provenance/TTL/tools, incremental KB indexing, CLI kb/memory, and privacy audit."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from open_voice_agent.cli import main as cli_main
from open_voice_agent.knowledge import (
    HybridKnowledgeRetriever,
    KnowledgeChunk,
    SqliteKnowledgeBase,
    _cosine_similarity,
    build_knowledge_tools,
)
from open_voice_agent.memory import SqliteMemoryStore, build_memory_tools


def test_memory_provenance_ttl_forget_migration_and_tools(tmp_path: Path) -> None:
    # 1. Verify non-destructive migration of a legacy memory_facts schema without source/confidence/expires_at.
    db_path = tmp_path / "legacy_mem.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE memory_facts (key TEXT PRIMARY KEY, value TEXT NOT NULL, category TEXT NOT NULL, updated_at REAL)"
    )
    conn.execute(
        "INSERT INTO memory_facts (key, value, category, updated_at) VALUES (?, ?, ?, ?)",
        ("old_pref", "简洁回答", "preference", time.time()),
    )
    conn.commit()
    conn.close()

    store = SqliteMemoryStore(db_path)
    try:
        with pytest.raises(ValueError, match="confidence"):
            store.remember_sync("bad", "v", confidence=1.5)
        with pytest.raises(ValueError, match="ttl_s"):
            store.remember_sync("bad", "v", ttl_s=0)

        store.remember_sync("budget", "1280万元", source="tool", confidence=0.95)
        store.remember_sync("temp", "马上过期", ttl_s=0.02)
        time.sleep(0.05)

        active = store.list_sync()
        keys = {f.key for f in active}
        assert "old_pref" in keys and "budget" in keys and "temp" not in keys
        all_rows = store.list_sync(include_expired=True)
        assert any(f.key == "temp" for f in all_rows)

        assert store.forget_sync("   ") is False
        assert store.forget_sync("missing") is False

        async def _run_tools() -> None:
            tools = {t.name: t for t in build_memory_tools(store)}
            assert set(tools) == {"remember_fact", "recall_memory", "forget_fact"}
            saved = json.loads(
                await tools["remember_fact"].handler({"key": "city", "value": "北京", "category": "profile"})
            )
            assert saved["saved"] is True
            assert "Error" in await tools["remember_fact"].handler({"key": "", "value": "x"})
            recalled = json.loads(await tools["recall_memory"].handler({"query": "北京", "limit": 3}))
            assert any(item["key"] == "city" for item in recalled)
            forgot = json.loads(await tools["forget_fact"].handler({"key": "city"}))
            assert forgot["forgotten"] is True
            assert "Error" in await tools["forget_fact"].handler({"key": ""})

        asyncio.run(_run_tools())
    finally:
        store.close()


def test_knowledge_incremental_indexing_and_tool(tmp_path: Path) -> None:
    doc = tmp_path / "arch.md"
    doc.write_text("知识库架构支持增量刷新和 BM25 检索。", encoding="utf-8")
    kb = SqliteKnowledgeBase(tmp_path / "kb.sqlite")
    try:
        assert kb.add_directory(tmp_path) == 1
        # Unchanged file skipped on second pass
        assert kb.add_directory(tmp_path) == 0

        async def _run_tool() -> None:
            tools = {t.name: t for t in build_knowledge_tools(kb)}
            empty = await tools["search_knowledge"].handler({"query": "  "})
            assert "Error" in empty or not empty or "未" in empty
            res = await tools["search_knowledge"].handler({"query": "知识库", "top_k": 2})
            assert "[arch.md]" in res and "BM25" in res

        asyncio.run(_run_tool())
    finally:
        kb.close()


def test_cli_kb_and_memory_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("低延迟实时语音使用 SmartTurn 语义断句。", encoding="utf-8")
    kb_db = tmp_path / "kb.sqlite"
    mem_db = tmp_path / "mem.sqlite"

    def _run(argv: list[str]) -> str:
        monkeypatch.setattr(sys, "argv", ["ova", *argv])
        cli_main()
        return capsys.readouterr().out

    assert json.loads(_run(["kb", "index", str(docs), "--db", str(kb_db)]))["indexed_chunks"] == 1
    assert len(json.loads(_run(["kb", "search", "SmartTurn", "--db", str(kb_db)]))) == 1

    assert json.loads(_run(["memory", "add", "owner", "demo", "--db", str(mem_db)]))["saved"] is True
    assert json.loads(_run(["memory", "list", "--db", str(mem_db)]))[0]["key"] == "owner"
    assert json.loads(_run(["memory", "forget", "owner", "--db", str(mem_db)]))["forgotten"] is True


def test_hybrid_knowledge_retriever_fusion_and_edge_cases(tmp_path: Path) -> None:
    class _FakeEmbedder:
        async def embed(self, text: str) -> tuple[float, ...]:
            low = text.lower()
            if "empty" in low:
                return ()
            if "car" in low or "automobile" in low:
                return (1.0, 0.0)
            if "budget" in low or "cost" in low:
                return (0.0, 1.0)
            return (0.0, 0.0)

    assert _cosine_similarity((), ()) == 0.0
    assert _cosine_similarity((1.0,), (1.0, 0.0)) == 0.0
    assert _cosine_similarity((0.0, 0.0), (1.0, 0.0)) == 0.0
    assert _cosine_similarity((1.0, 0.0), (1.0, 0.0)) == pytest.approx(1.0)

    kb = SqliteKnowledgeBase(tmp_path / "hybrid.sqlite")
    try:
        kb.add_document(
            chunk_id="c1",
            title="exact",
            content="Automobile maintenance schedule and tire pressure.",
            source="auto.md",
        )
        kb.add_document(
            chunk_id="c2",
            title="finance",
            content="Annual cost report for Q4 operations.",
            source="fin.md",
        )

        with pytest.raises(ValueError, match="vector_weight"):
            HybridKnowledgeRetriever(kb, vector_weight=1.2)
        with pytest.raises(ValueError, match="candidate_k"):
            HybridKnowledgeRetriever(kb, candidate_k=0)

        async def _run() -> None:
            lex_only = HybridKnowledgeRetriever(kb)
            assert await lex_only.retrieve("car", top_k=0) == ()
            assert await lex_only.retrieve("   ", top_k=2) == ()
            await lex_only.index_chunk(KnowledgeChunk(chunk_id="noop", title="t", content="c", score=0.0))
            assert len(await lex_only.retrieve("automobile", top_k=2)) == 1

            hybrid = HybridKnowledgeRetriever(kb, embedder=_FakeEmbedder(), vector_weight=0.85)
            # Empty embedding is ignored cleanly.
            await hybrid.index_chunk(KnowledgeChunk(chunk_id="e0", title="empty", content="empty", score=0.0))
            # Before indexing any non-empty vectors, falls back to lexical.
            assert (await hybrid.retrieve("automobile", top_k=1))[0].source == "auto.md"

            await hybrid.index_chunk(
                KnowledgeChunk(chunk_id="c1", title="auto", content="automobile guide", score=0.0, source="auto.md")
            )
            await hybrid.index_chunk(
                KnowledgeChunk(chunk_id="c2", title="fin", content="cost report", score=0.0, source="fin.md")
            )
            # Paraphrase query "car" has zero lexical overlap with "automobile", yet ranks first via dense vector!
            hits = await hybrid.retrieve("car", top_k=2)
            assert hits[0].chunk_id == "c1"
            assert hits[0].score > hits[1].score
            # Zero-norm query yields zero similarity without dividing by zero.
            assert len(await hybrid.retrieve("unrelated", top_k=2)) == 2

        asyncio.run(_run())
    finally:
        kb.close()


def test_kb_and_memory_lru_cache_invalidation_and_ttl(tmp_path: Path) -> None:
    kb = SqliteKnowledgeBase(tmp_path / "wal_kb.sqlite", cache_size=1)
    try:
        kb.add_document(chunk_id="d1", title="alpha", content="voice latency test alpha", source="a.md")
        kb.add_document(chunk_id="d2", title="beta", content="voice latency test beta", source="b.md")
        hit1 = kb.search_sync("alpha", top_k=1)
        hit1_cached = kb.search_sync("alpha", top_k=1)
        assert hit1 == hit1_cached
        # Trigger LRU eviction (cache_size=1).
        assert kb.search_sync("beta", top_k=1)[0].chunk_id == "d2"
        # Mutation invalidates cached query results immediately.
        kb.add_document(chunk_id="d1", title="alpha", content="updated alpha content", source="a.md")
        assert "updated" in kb.search_sync("alpha", top_k=1)[0].content
        # Deduplicated as_tool delegates to build_knowledge_tools cleanly.
        tool = kb.as_tool(name="kb_lookup", top_k=1)
        assert tool.name == "kb_lookup"
        assert "updated" in asyncio.run(tool.handler({"query": "alpha"}))
    finally:
        kb.close()

    mem = SqliteMemoryStore(tmp_path / "wal_mem.sqlite", cache_size=1)
    try:
        mem.remember_sync("ephemeral", "短命记忆", ttl_s=0.03)
        mem.remember_sync("keep", "持久记忆")
        # Populate recall cache while ephemeral is alive.
        assert any(f.key == "ephemeral" for f in mem.recall_sync("短命", limit=2))
        # Trigger cache hit before expiry, then wait past TTL and ensure stale cache is evicted.
        assert any(f.key == "ephemeral" for f in mem.recall_sync("短命", limit=2))
        time.sleep(0.05)
        assert all(f.key != "ephemeral" for f in mem.recall_sync("短命", limit=2))
        # Trigger LRU eviction for cache_size=1.
        assert mem.recall_sync("持久", limit=1)[0].key == "keep"
        assert mem.recall_sync("短命", limit=1) is not None
    finally:
        mem.close()


def test_privacy_audit_script_passes_on_repo() -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import audit_privacy

    findings: list[Any] = audit_privacy.audit()
    assert findings == [], f"Privacy audit findings: {findings}"
