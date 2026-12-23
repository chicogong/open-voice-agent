"""Zero-dependency persistent long-term memory store with provenance, TTL, and native tools."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from open_voice_agent.knowledge import _query_terms
from open_voice_agent.runtime.providers import ToolDefinition


@dataclass(frozen=True, slots=True)
class MemoryFact:
    """One enduring fact, preference, or domain hotword recalled across turns/sessions."""

    key: str
    value: str
    category: str = "fact"
    updated_at: float = 0.0
    source: str = "user"
    confidence: float = 1.0
    expires_at: float | None = None


@runtime_checkable
class MemoryStore(Protocol):
    """Async long-term memory protocol designed for zero TTFT regression."""

    async def recall(self, query: str, *, limit: int = 5) -> tuple[MemoryFact, ...]:
        """Recall relevant facts for the current user utterance."""

    async def remember(self, key: str, value: str, *, category: str = "fact") -> None:
        """Persist or update a single memory fact."""

    async def record_turn(self, user_text: str, assistant_text: str) -> None:
        """Record a completed turn asynchronously after playback/generation."""


FactExtractor = Callable[[str, str], list[tuple[str, str, str]]]


class SqliteMemoryStore:
    """Lightweight SQLite-backed long-term memory with provenance, TTL, hotwords, and async turn logging."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        extractor: FactExtractor | None = None,
        cache_size: int = 256,
    ) -> None:
        self._db_path = str(db_path)
        self._extractor = extractor
        self._cache_size = max(0, cache_size)
        self._facts_cache: tuple[tuple[MemoryFact, frozenset[str]], ...] | None = None
        self._recall_cache: OrderedDict[tuple[str, int], tuple[MemoryFact, ...]] = OrderedDict()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA temp_store=MEMORY")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_facts (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'fact',
                updated_at REAL NOT NULL,
                source TEXT NOT NULL DEFAULT 'user',
                confidence REAL NOT NULL DEFAULT 1.0,
                expires_at REAL
            )
            """
        )
        # Non-destructive migration for pre-existing memory_facts tables.
        existing = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(memory_facts)").fetchall()}
        for col, ddl in (
            ("source", "ALTER TABLE memory_facts ADD COLUMN source TEXT NOT NULL DEFAULT 'user'"),
            ("confidence", "ALTER TABLE memory_facts ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0"),
            ("expires_at", "ALTER TABLE memory_facts ADD COLUMN expires_at REAL"),
        ):
            if col not in existing:
                self._conn.execute(ddl)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def remember_sync(
        self,
        key: str,
        value: str,
        *,
        category: str = "fact",
        source: str = "user",
        confidence: float = 1.0,
        ttl_s: float | None = None,
    ) -> None:
        clean_key = key.strip()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError("key and value must not be empty")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0.0, 1.0]")
        if ttl_s is not None and ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        now = time.time()
        expires_at = (now + ttl_s) if ttl_s is not None else None
        self._conn.execute(
            """
            INSERT INTO memory_facts (key, value, category, updated_at, source, confidence, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                category = excluded.category,
                updated_at = excluded.updated_at,
                source = excluded.source,
                confidence = excluded.confidence,
                expires_at = excluded.expires_at
            """,
            (clean_key, clean_val, category.strip() or "fact", now, source.strip() or "user", confidence, expires_at),
        )
        self._conn.commit()
        self._invalidate_cache()

    def _invalidate_cache(self) -> None:
        self._facts_cache = None
        self._recall_cache.clear()

    def _load_facts_cache(self) -> tuple[tuple[MemoryFact, frozenset[str]], ...]:
        if self._facts_cache is None:
            rows = self._conn.execute(
                "SELECT key, value, category, updated_at, source, confidence, expires_at "
                "FROM memory_facts ORDER BY updated_at DESC"
            ).fetchall()
            self._facts_cache = tuple(
                (
                    MemoryFact(
                        key=str(row[0]),
                        value=str(row[1]),
                        category=str(row[2]),
                        updated_at=float(row[3]),
                        source=str(row[4]),
                        confidence=float(row[5]),
                        expires_at=float(row[6]) if row[6] is not None else None,
                    ),
                    frozenset(_query_terms(f"{row[0]} {row[1]}")),
                )
                for row in rows
            )
        return self._facts_cache

    def forget_sync(self, key: str) -> bool:
        clean_key = key.strip()
        if not clean_key:
            return False
        cur = self._conn.execute("DELETE FROM memory_facts WHERE key = ?", (clean_key,))
        self._conn.commit()
        if cur.rowcount > 0:
            self._invalidate_cache()
        return cur.rowcount > 0

    def list_sync(self, *, include_expired: bool = False) -> tuple[MemoryFact, ...]:
        now = time.time()
        cached = self._load_facts_cache()
        if include_expired:
            return tuple(fact for fact, _ in cached)
        return tuple(fact for fact, _ in cached if fact.expires_at is None or fact.expires_at > now)

    def recall_sync(self, query: str, *, limit: int = 5) -> tuple[MemoryFact, ...]:
        if limit <= 0:
            return ()
        now = time.time()
        cache_key = (query.strip(), limit)
        cached_hits = self._recall_cache.get(cache_key)
        if cached_hits is not None:
            if all(f.expires_at is None or f.expires_at > now for f in cached_hits):
                self._recall_cache.move_to_end(cache_key)
                return cached_hits
            self._recall_cache.pop(cache_key, None)
        entries = self._load_facts_cache()
        if not entries:
            return ()
        terms = set(_query_terms(cache_key[0]))
        scored: list[tuple[float, float, MemoryFact]] = []
        for fact, fact_terms in entries:
            if fact.expires_at is not None and fact.expires_at <= now:
                continue
            overlap = len(terms & fact_terms) if terms else 0
            boost = 1.0 if fact.category in {"profile", "preference"} else 0.0
            scored.append(((overlap + boost) * fact.confidence, fact.updated_at, fact))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        result = tuple(item[2] for item in scored[:limit])
        if self._cache_size > 0:
            self._recall_cache[cache_key] = result
            if len(self._recall_cache) > self._cache_size:
                self._recall_cache.popitem(last=False)
        return result

    def hotwords_sync(self) -> tuple[str, ...]:
        """Return non-expired domain hotwords (e.g. for ASR bias or post-correction)."""
        return tuple(f.value for f in self.list_sync(include_expired=False) if f.category == "hotword")

    def record_turn_sync(self, user_text: str, assistant_text: str) -> None:
        now = time.time()
        self._conn.execute(
            "INSERT INTO memory_turns (user_text, assistant_text, created_at) VALUES (?, ?, ?)",
            (user_text.strip(), assistant_text.strip(), now),
        )
        if self._extractor is not None:
            for key, value, category in self._extractor(user_text, assistant_text):
                if key.strip() and value.strip():
                    self.remember_sync(key, value, category=category, source="auto_extract")
        self._conn.commit()

    async def recall(self, query: str, *, limit: int = 5) -> tuple[MemoryFact, ...]:
        return await asyncio.to_thread(self.recall_sync, query, limit=limit)

    async def remember(self, key: str, value: str, *, category: str = "fact") -> None:
        await asyncio.to_thread(self.remember_sync, key, value, category=category)

    async def forget(self, key: str) -> bool:
        return await asyncio.to_thread(self.forget_sync, key)

    async def record_turn(self, user_text: str, assistant_text: str) -> None:
        await asyncio.to_thread(self.record_turn_sync, user_text, assistant_text)

    async def hotwords(self) -> tuple[str, ...]:
        return await asyncio.to_thread(self.hotwords_sync)

    def close(self) -> None:
        self._conn.close()

    async def aclose(self) -> None:
        self.close()


def build_memory_tools(memory: MemoryStore) -> tuple[ToolDefinition, ...]:
    """Expose native LLM tool definitions for reading, saving, and deleting long-term memory."""

    async def _remember(args: Mapping[str, Any]) -> str:
        key = str(args.get("key") or "").strip()
        value = str(args.get("value") or "").strip()
        category = str(args.get("category") or "fact").strip() or "fact"
        if not key or not value:
            return "Error: key and value are required"
        await memory.remember(key, value, category=category)
        return json.dumps({"saved": True, "key": key, "value": value, "category": category}, ensure_ascii=False)

    async def _recall(args: Mapping[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        raw_limit = args.get("limit", 5)
        limit = int(raw_limit) if isinstance(raw_limit, int) and not isinstance(raw_limit, bool) else 5
        facts = await memory.recall(query, limit=max(1, min(limit, 20)))
        return json.dumps(
            [{"key": f.key, "value": f.value, "category": f.category} for f in facts],
            ensure_ascii=False,
        )

    async def _forget(args: Mapping[str, Any]) -> str:
        key = str(args.get("key") or "").strip()
        if not key:
            return "Error: key is required"
        if isinstance(memory, SqliteMemoryStore):
            removed = await memory.forget(key)
            return json.dumps({"forgotten": removed, "key": key}, ensure_ascii=False)
        return json.dumps(
            {"forgotten": False, "key": key, "error": "store does not support forget"},
            ensure_ascii=False,
        )

    return (
        ToolDefinition(
            name="remember_fact",
            description="Save or update a persistent fact, preference, or hotword in long-term memory.",
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Short unique memory key."},
                    "value": {"type": "string", "description": "Exact value to remember."},
                    "category": {
                        "type": "string",
                        "enum": ["fact", "preference", "profile", "hotword"],
                    },
                },
                "required": ["key", "value"],
            },
            handler=_remember,
        ),
        ToolDefinition(
            name="recall_memory",
            description="Search persistent long-term memory facts and preferences relevant to a query.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords or question to recall."},
                    "limit": {"type": "integer", "description": "Maximum number of facts to return."},
                },
                "required": ["query"],
            },
            handler=_recall,
        ),
        ToolDefinition(
            name="forget_fact",
            description="Delete an obsolete or incorrect fact from persistent long-term memory by key.",
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Exact memory key to delete."},
                },
                "required": ["key"],
            },
            handler=_forget,
        ),
    )
