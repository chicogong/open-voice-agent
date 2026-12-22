"""Zero-dependency persistent long-term memory store with hotword extraction."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from open_voice_agent.knowledge import _query_terms


@dataclass(frozen=True, slots=True)
class MemoryFact:
    """One enduring fact, preference, or domain hotword recalled across turns/sessions."""

    key: str
    value: str
    category: str = "fact"
    updated_at: float = 0.0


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
    """Lightweight SQLite-backed long-term memory with hotword support and async turn logging."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        extractor: FactExtractor | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._extractor = extractor
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_facts (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'fact',
                updated_at REAL NOT NULL
            )
            """
        )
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

    def remember_sync(self, key: str, value: str, *, category: str = "fact") -> None:
        clean_key = key.strip()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError("key and value must not be empty")
        now = time.time()
        self._conn.execute(
            """
            INSERT INTO memory_facts (key, value, category, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                category = excluded.category,
                updated_at = excluded.updated_at
            """,
            (clean_key, clean_val, category.strip() or "fact", now),
        )
        self._conn.commit()

    def recall_sync(self, query: str, *, limit: int = 5) -> tuple[MemoryFact, ...]:
        if limit <= 0:
            return ()
        rows = self._conn.execute(
            "SELECT key, value, category, updated_at FROM memory_facts ORDER BY updated_at DESC"
        ).fetchall()
        if not rows:
            return ()
        terms = set(_query_terms(query))
        scored: list[tuple[int, float, MemoryFact]] = []
        for row in rows:
            fact = MemoryFact(
                key=str(row[0]),
                value=str(row[1]),
                category=str(row[2]),
                updated_at=float(row[3]),
            )
            fact_terms = set(_query_terms(f"{fact.key} {fact.value}"))
            overlap = len(terms & fact_terms) if terms else 0
            # Profile/preference facts always get a small baseline boost
            boost = 1 if fact.category in {"profile", "preference"} else 0
            scored.append((overlap + boost, fact.updated_at, fact))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return tuple(item[2] for item in scored[:limit])

    def hotwords_sync(self) -> tuple[str, ...]:
        """Return stored domain hotwords (e.g. for ASR bias or post-correction)."""
        rows = self._conn.execute(
            "SELECT value FROM memory_facts WHERE category = 'hotword' ORDER BY updated_at DESC"
        ).fetchall()
        return tuple(str(row[0]) for row in rows)

    def record_turn_sync(self, user_text: str, assistant_text: str) -> None:
        now = time.time()
        self._conn.execute(
            "INSERT INTO memory_turns (user_text, assistant_text, created_at) VALUES (?, ?, ?)",
            (user_text.strip(), assistant_text.strip(), now),
        )
        if self._extractor is not None:
            for key, value, category in self._extractor(user_text, assistant_text):
                if key.strip() and value.strip():
                    self.remember_sync(key, value, category=category)
        self._conn.commit()

    async def recall(self, query: str, *, limit: int = 5) -> tuple[MemoryFact, ...]:
        return await asyncio.to_thread(self.recall_sync, query, limit=limit)

    async def remember(self, key: str, value: str, *, category: str = "fact") -> None:
        await asyncio.to_thread(self.remember_sync, key, value, category=category)

    async def record_turn(self, user_text: str, assistant_text: str) -> None:
        await asyncio.to_thread(self.record_turn_sync, user_text, assistant_text)

    async def hotwords(self) -> tuple[str, ...]:
        return await asyncio.to_thread(self.hotwords_sync)

    def close(self) -> None:
        self._conn.close()

    async def aclose(self) -> None:
        self.close()
