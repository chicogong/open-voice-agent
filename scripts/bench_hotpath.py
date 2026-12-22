#!/usr/bin/env python3
"""Micro-benchmark local hot paths (FTS5 KB, SQLite memory, clause segmenter)."""

from __future__ import annotations

import json
import time

from open_voice_agent.interpreter import IncrementalSentenceSegmenter
from open_voice_agent.knowledge import SqliteKnowledgeBase
from open_voice_agent.memory import SqliteMemoryStore


def main() -> None:
    kb = SqliteKnowledgeBase(":memory:")
    for i in range(100):
        kb.add_document(
            chunk_id=f"doc-{i}",
            title=f"模块 {i}",
            content=f"实时语音第 {i} 号文档，延迟目标 350 毫秒，支持 SmartTurn 打断。",
            source=f"doc-{i}.md",
        )
    t0 = time.perf_counter()
    for _ in range(500):
        kb.search_sync("实时语音 350", top_k=3)
    kb_us = (time.perf_counter() - t0) / 500 * 1_000_000
    kb.close()

    mem = SqliteMemoryStore(":memory:")
    for i in range(50):
        mem.remember_sync(f"k{i}", f"预算 {i * 10} 万元", category="fact")
    t1 = time.perf_counter()
    for _ in range(500):
        mem.recall_sync("预算", limit=5)
    mem_us = (time.perf_counter() - t1) / 500 * 1_000_000
    mem.close()

    seg = IncrementalSentenceSegmenter(min_clause_chars=8, max_chars=72)
    t2 = time.perf_counter()
    for _ in range(5000):
        seg.push("今天我们把语音延迟压到了 350 毫秒，准确率保持 100%。", force_final=True)
    seg_us = (time.perf_counter() - t2) / 5000 * 1_000_000

    print(
        json.dumps(
            {
                "kb_fts5_search_us": round(kb_us, 1),
                "memory_recall_us": round(mem_us, 1),
                "segmenter_push_us": round(seg_us, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
