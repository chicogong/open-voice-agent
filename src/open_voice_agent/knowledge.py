"""Zero-dependency knowledge retrieval (local SQLite FTS5 + HTTP RAG adapters)."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
import urllib.request
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from open_voice_agent.runtime.providers import ToolDefinition

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def build_knowledge_tools(knowledge: KnowledgeRetriever) -> tuple[ToolDefinition, ...]:
    """Expose knowledge retrieval as an explicit LLM tool for grounded Q&A."""

    async def _search(args: Mapping[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        top_k = int(args.get("top_k") or 3)
        if not query:
            return "Error: query is required."
        chunks = await knowledge.retrieve(query, top_k=top_k)
        if not chunks:
            return "No matching knowledge chunks found."
        return "\n".join(f"[{c.source or c.title}] {c.content}" for c in chunks)

    return (
        ToolDefinition(
            name="search_knowledge",
            description="Search the local or remote knowledge base for grounded facts and documentation.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords to search."},
                    "top_k": {"type": "integer", "description": "Max chunks to return (default 3)."},
                },
                "required": ["query"],
            },
            handler=_search,
        ),
    )


def _tokenize_for_fts(text: str) -> str:
    """Produce a space-delimited FTS5 token stream supporting both CJK bigrams and Latin words."""
    tokens: list[str] = []
    for match in _WORD_RE.finditer(text.lower()):
        tokens.append(match.group(0))
    for match in _CJK_RE.finditer(text):
        run = match.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                tokens.append(run[idx : idx + 2])
            for ch in run:
                tokens.append(ch)
    return " ".join(tokens)


def _query_terms(query: str) -> list[str]:
    """Extract deduplicated search terms (Latin words + CJK bigrams, fallback single CJK chars)."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        if term and term not in seen:
            seen.add(term)
            terms.append(term)

    for match in _WORD_RE.finditer(query.lower()):
        _add(match.group(0))
    for match in _CJK_RE.finditer(query):
        run = match.group(0)
        if len(run) == 1:
            _add(run)
        else:
            for idx in range(len(run) - 1):
                _add(run[idx : idx + 2])
    return terms


@dataclass(frozen=True, slots=True)
class KnowledgeChunk:
    """One retrieved knowledge snippet suitable for voice prompt grounding."""

    chunk_id: str
    title: str
    content: str
    score: float = 0.0
    source: str = ""


@runtime_checkable
class KnowledgeRetriever(Protocol):
    """Async retriever protocol for low-latency voice RAG pre-fetch or tool use."""

    async def retrieve(self, query: str, *, top_k: int = 3) -> tuple[KnowledgeChunk, ...]:
        """Return up to ``top_k`` relevant knowledge chunks for ``query``."""


class SqliteKnowledgeBase:
    """Zero-dependency local knowledge base backed by SQLite FTS5 BM25 + CJK bigrams."""

    def __init__(self, db_path: str | Path = ":memory:", *, cache_size: int = 256) -> None:
        self._db_path = str(db_path)
        self._cache_size = max(0, cache_size)
        self._query_cache: OrderedDict[tuple[str, int], tuple[KnowledgeChunk, ...]] = OrderedDict()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA temp_store=MEMORY")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_docs (
                chunk_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(
                chunk_id UNINDEXED,
                tokens,
                tokenize='unicode61'
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_files (
                source TEXT PRIMARY KEY,
                mtime_ns INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def add_document(
        self,
        *,
        chunk_id: str,
        title: str,
        content: str,
        source: str = "",
    ) -> None:
        """Insert or replace a single document chunk into the local FTS5 index."""
        clean_id = chunk_id.strip()
        if not clean_id:
            raise ValueError("chunk_id must not be empty")
        tokens = _tokenize_for_fts(f"{title} {content}")
        self._conn.execute("DELETE FROM kb_fts WHERE chunk_id = ?", (clean_id,))
        self._conn.execute(
            """
            INSERT INTO kb_docs (chunk_id, title, content, source)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(chunk_id) DO UPDATE SET
                title = excluded.title,
                content = excluded.content,
                source = excluded.source
            """,
            (clean_id, title.strip(), content.strip(), source.strip()),
        )
        self._conn.execute(
            "INSERT INTO kb_fts (chunk_id, tokens) VALUES (?, ?)",
            (clean_id, tokens),
        )
        self._conn.commit()
        self._query_cache.clear()

    def add_directory(
        self,
        directory: str | Path,
        *,
        suffixes: tuple[str, ...] = (".md", ".txt"),
        chunk_chars: int = 600,
    ) -> int:
        """Index all matching text/markdown files under ``directory`` into chunks."""
        root = Path(directory)
        count = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            stat = path.stat()
            rel = str(path.relative_to(root))
            prev = self._conn.execute(
                "SELECT mtime_ns, size_bytes FROM kb_files WHERE source = ?",
                (rel,),
            ).fetchone()
            if prev is not None and prev[0] == stat.st_mtime_ns and prev[1] == stat.st_size:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue
            self._conn.execute(
                "DELETE FROM kb_fts WHERE chunk_id IN (SELECT chunk_id FROM kb_docs WHERE source = ?)",
                (rel,),
            )
            self._conn.execute("DELETE FROM kb_docs WHERE source = ?", (rel,))
            for idx in range(0, len(text), chunk_chars):
                piece = text[idx : idx + chunk_chars].strip()
                if not piece:
                    continue
                self.add_document(
                    chunk_id=f"{rel}#{idx // chunk_chars}",
                    title=path.stem,
                    content=piece,
                    source=rel,
                )
                count += 1
            self._conn.execute(
                """
                INSERT INTO kb_files (source, mtime_ns, size_bytes)
                VALUES (?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    mtime_ns = excluded.mtime_ns,
                    size_bytes = excluded.size_bytes
                """,
                (rel, stat.st_mtime_ns, stat.st_size),
            )
            self._conn.commit()
        return count

    def search_sync(self, query: str, *, top_k: int = 3) -> tuple[KnowledgeChunk, ...]:
        """Run synchronous BM25 FTS5 retrieval with bounded LRU caching (~1 µs warm hit)."""
        clean = query.strip()
        if top_k <= 0 or not clean:
            return ()
        cache_key = (clean, top_k)
        cached = self._query_cache.get(cache_key)
        if cached is not None:
            self._query_cache.move_to_end(cache_key)
            return cached
        terms = _query_terms(clean)
        if not terms:
            return ()
        match_expr = " OR ".join(f'"{term}"' for term in terms[:16])
        rows = self._conn.execute(
            """
            SELECT d.chunk_id, d.title, d.content, d.source, bm25(kb_fts) AS rank
            FROM kb_fts
            JOIN kb_docs AS d ON d.chunk_id = kb_fts.chunk_id
            WHERE kb_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
            """,
            (match_expr, top_k),
        ).fetchall()
        result = tuple(
            KnowledgeChunk(
                chunk_id=str(row[0]),
                title=str(row[1]),
                content=str(row[2]),
                source=str(row[3]),
                score=round(max(0.0, -float(row[4])), 4),
            )
            for row in rows
        )
        if self._cache_size > 0:
            self._query_cache[cache_key] = result
            if len(self._query_cache) > self._cache_size:
                self._query_cache.popitem(last=False)
        return result

    async def retrieve(self, query: str, *, top_k: int = 3) -> tuple[KnowledgeChunk, ...]:
        """Retrieve relevant chunks asynchronously without blocking the event loop."""
        return await asyncio.to_thread(self.search_sync, query, top_k=top_k)

    def as_tool(
        self,
        *,
        name: str = "search_knowledge",
        description: str = "Search the local knowledge base for factual context.",
        top_k: int = 3,
    ) -> ToolDefinition:
        """Expose this knowledge base as a ``ToolDefinition`` for on-demand LLM tool calling."""
        base = build_knowledge_tools(self)[0]

        async def _handler(arguments: Mapping[str, Any]) -> str:
            res = base.handler({**arguments, "top_k": top_k})
            return await res if not isinstance(res, str) else res

        return ToolDefinition(name=name, description=description, parameters=base.parameters, handler=_handler)

    def close(self) -> None:
        self._conn.close()

    async def aclose(self) -> None:
        self.close()


class HttpKnowledgeRetriever:
    """Zero-dependency HTTP RAG adapter (compatible with kb-gateway style JSON endpoints)."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 0.25,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> None:
        self._endpoint_url = endpoint_url.strip()
        if not self._endpoint_url:
            raise ValueError("endpoint_url must not be empty")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._extra_payload = dict(extra_payload or {})

    def _post_sync(self, query: str, top_k: int) -> tuple[KnowledgeChunk, ...]:
        payload: dict[str, Any] = {**self._extra_payload, "query": query, "top_k": top_k}
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(
            self._endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        items = raw.get("results") or raw.get("chunks") or raw.get("documents") or []
        chunks: list[KnowledgeChunk] = []
        for idx, item in enumerate(items[:top_k]):
            if not isinstance(item, Mapping):
                continue
            content = str(item.get("content") or item.get("text") or "").strip()
            if not content:
                continue
            chunks.append(
                KnowledgeChunk(
                    chunk_id=str(item.get("id") or item.get("chunk_id") or f"http-{idx}"),
                    title=str(item.get("title") or item.get("source") or f"doc-{idx}"),
                    content=content,
                    score=float(item.get("score") or 0.0),
                    source=str(item.get("source") or ""),
                )
            )
        return tuple(chunks)

    async def retrieve(self, query: str, *, top_k: int = 3) -> tuple[KnowledgeChunk, ...]:
        """Query the remote RAG service with strict timeout; never raises on transient failures."""
        if top_k <= 0 or not query.strip():
            return ()
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._post_sync, query, top_k),
                timeout=self._timeout_s,
            )
        except Exception:
            return ()


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal pluggable async embedding provider (zero core dependencies)."""

    async def embed(self, text: str) -> tuple[float, ...]:
        """Return a dense vector embedding for ``text``."""


def _normalize_vector(vec: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return ()
    return tuple(x / norm for x in vec)


def _cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HybridKnowledgeRetriever:
    """Fuse lexical FTS5/BM25 retrieval with optional dense cosine similarity.

    Uses vector-biased linear fusion (default ``vector_weight=0.85``) which
    preserves paraphrase recall better than equal-weight RRF while retaining
    exact-match lexical hits for error codes, IDs, and numbers.
    """

    def __init__(
        self,
        lexical: KnowledgeRetriever,
        *,
        embedder: EmbeddingProvider | None = None,
        vector_weight: float = 0.85,
        candidate_k: int = 12,
    ) -> None:
        if not 0.0 <= vector_weight <= 1.0:
            raise ValueError("vector_weight must be in [0.0, 1.0]")
        if candidate_k < 1:
            raise ValueError("candidate_k must be positive")
        self._lexical = lexical
        self._embedder = embedder
        self._vector_weight = vector_weight
        self._candidate_k = candidate_k
        self._vectors: dict[str, tuple[KnowledgeChunk, tuple[float, ...]]] = {}

    async def index_chunk(self, chunk: KnowledgeChunk) -> None:
        """Store a dense vector for ``chunk`` when an ``EmbeddingProvider`` is configured."""
        if self._embedder is None:
            return
        vec = await self._embedder.embed(f"{chunk.title} {chunk.content}")
        unit = _normalize_vector(vec)
        if unit:
            self._vectors[chunk.chunk_id] = (chunk, unit)

    async def retrieve(self, query: str, *, top_k: int = 3) -> tuple[KnowledgeChunk, ...]:
        if top_k <= 0 or not query.strip():
            return ()
        lex_hits = await self._lexical.retrieve(query, top_k=max(top_k, self._candidate_k))
        if self._embedder is None or not self._vectors:
            return lex_hits[:top_k]

        q_unit = _normalize_vector(await self._embedder.embed(query))
        lex_weight = 1.0 - self._vector_weight
        candidates: dict[str, KnowledgeChunk] = {}
        lex_scores: dict[str, float] = {}
        for rank, chunk in enumerate(lex_hits):
            candidates[chunk.chunk_id] = chunk
            # Normalize reciprocal rank into (0, 1].
            lex_scores[chunk.chunk_id] = 1.0 / (rank + 1.0)

        vec_scores: dict[str, float] = {}
        if q_unit:
            q_len = len(q_unit)
            for cid, (chunk, unit) in self._vectors.items():
                candidates.setdefault(cid, chunk)
                if len(unit) == q_len:
                    sim = sum(x * y for x, y in zip(q_unit, unit, strict=True))
                    if sim > 0.0:
                        vec_scores[cid] = sim
        else:
            for cid, (chunk, _) in self._vectors.items():
                candidates.setdefault(cid, chunk)

        fused = [
            (
                self._vector_weight * vec_scores.get(cid, 0.0) + lex_weight * lex_scores.get(cid, 0.0),
                chunk,
            )
            for cid, chunk in candidates.items()
        ]
        fused.sort(key=lambda item: item[0], reverse=True)
        return tuple(
            KnowledgeChunk(
                chunk_id=c.chunk_id,
                title=c.title,
                content=c.content,
                score=round(score, 4),
                source=c.source,
            )
            for score, c in fused[:top_k]
        )
