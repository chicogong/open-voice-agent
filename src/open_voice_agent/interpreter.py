"""Simultaneous interpretation and debounced speculative pre-translation.

Zero-dependency module combining:
- ``IncrementalSentenceSegmenter``: punctuation-first, prefix-deduplicating
  clause segmentation so spoken TTS never repeats jittered partial transcripts.
- ``SimultaneousTranslator``: contextual LLM translation with LRU caching,
  glossary/number-preservation guardrails, debounced speculative pre-translation
  for live bilingual subtitles, and optional fallback translation.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from open_voice_agent.runtime.providers import LLMProvider

_HARD_END = re.compile(r"[。！？.!?；;\n]")
_CLAUSE_END = re.compile(r"[，,、：:]")
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
_JAPANESE_RE = re.compile(r"[\u3040-\u30ff]")
_KOREAN_RE = re.compile(r"[\uac00-\ud7af]")

_LANG_NAMES: dict[str, str] = {
    "zh": "Simplified Chinese",
    "zh-CN": "Simplified Chinese",
    "zh-TW": "Traditional Chinese",
    "en": "English",
    "en-US": "English",
    "ja": "Japanese",
    "ja-JP": "Japanese",
    "ko": "Korean",
    "ko-KR": "Korean",
    "es": "Spanish",
    "es-ES": "Spanish",
    "fr": "French",
    "fr-FR": "French",
    "de": "German",
    "de-DE": "German",
}


def detect_language(text: str) -> str:
    """Best-effort lightweight script-based language tag."""
    if _JAPANESE_RE.search(text):
        return "ja-JP"
    if _KOREAN_RE.search(text):
        return "ko-KR"
    if _CHINESE_RE.search(text):
        return "zh-CN"
    return "en-US"


def _strip_common_prefix(text: str, committed: str) -> str:
    """Strip the already-committed prefix from cumulative ASR text safely."""
    if not committed:
        return text.lstrip()
    if text.startswith(committed):
        return text[len(committed) :].lstrip()
    # Allow minor punctuation/whitespace jitter between partial and final ASR.
    clean_c = re.sub(r"[\s，。！？,.!?;；:：、]", "", committed)
    if not clean_c:
        return text.lstrip()
    matched = 0
    for idx, ch in enumerate(text):
        if re.match(r"[\s，。！？,.!?;；:：、]", ch):
            continue
        if matched < len(clean_c) and ch == clean_c[matched]:
            matched += 1
            if matched == len(clean_c):
                return text[idx + 1 :].lstrip(" \t\r\n，。！？,.!?;；:：、")
        else:
            break
    return text.lstrip()


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    """Stable newly-committed clauses plus the still-mutable trailing tail."""

    stable: tuple[str, ...]
    unstable: str


class IncrementalSentenceSegmenter:
    """Extract stable clauses from cumulative streaming ASR updates without repeats."""

    def __init__(
        self,
        *,
        min_clause_chars: int = 8,
        max_chars: int = 72,
    ) -> None:
        if min_clause_chars <= 0:
            raise ValueError("min_clause_chars must be positive")
        if max_chars < min_clause_chars:
            raise ValueError("max_chars must be >= min_clause_chars")
        self.min_clause_chars = min_clause_chars
        self.max_chars = max_chars
        self._committed = ""

    def reset(self) -> None:
        self._committed = ""

    def push(self, cumulative_text: str, *, force_final: bool = False) -> SegmentationResult:
        """Feed cumulative utterance text; commit hard boundaries and long clauses."""
        text = cumulative_text.strip()
        if not text:
            return SegmentationResult((), "")

        remaining = _strip_common_prefix(text, self._committed)
        if not remaining:
            if force_final:
                self._committed = ""
            return SegmentationResult((), "")

        stable: list[str] = []
        while remaining:
            hard = _HARD_END.search(remaining)
            if hard is not None:
                cut = hard.end()
            elif len(remaining) >= self.min_clause_chars:
                clause = _CLAUSE_END.search(remaining, self.min_clause_chars)
                if clause is not None:
                    cut = clause.end()
                elif len(remaining) > self.max_chars:
                    cut = self._safe_split(remaining)
                else:
                    break
            else:
                break

            piece = remaining[:cut].strip()
            remaining = remaining[cut:].lstrip()
            if piece:
                stable.append(piece)
                self._committed = f"{self._committed}{piece}" if self._committed else piece

        if force_final:
            if remaining:
                stable.append(remaining)
                remaining = ""
            self._committed = ""

        return SegmentationResult(tuple(stable), remaining)

    def _safe_split(self, text: str) -> int:
        window = text[: self.max_chars + 1]
        for sep in ("，", ",", "、", " "):
            pos = window.rfind(sep)
            if pos >= self.max_chars // 2:
                return pos + 1
        return self.max_chars


@dataclass(frozen=True, slots=True)
class TranslationUpdate:
    """Single subtitle/audio translation update emitted by ``SimultaneousTranslator``."""

    source_lang: str
    target_lang: str
    source_text: str
    translated_text: str
    is_final: bool
    is_pre_translation: bool
    latency_ms: float
    from_cache: bool = False


FallbackTranslator = Callable[[str, str, str], Awaitable[str]]


class SimultaneousTranslator:
    """Context-aware streaming translator with pre-translation & LRU caching."""

    def __init__(
        self,
        llm: LLMProvider | None,
        *,
        source_lang: str = "zh-CN",
        target_lang: str = "en-US",
        glossary: Mapping[str, str] | None = None,
        context_turns: int = 4,
        cache_max_size: int = 512,
        debounce_s: float = 0.14,
        timeout_s: float = 4.0,
        fallback: FallbackTranslator | None = None,
    ) -> None:
        if cache_max_size < 1:
            raise ValueError("cache_max_size must be positive")
        if debounce_s < 0:
            raise ValueError("debounce_s must not be negative")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._llm = llm
        self.source_lang = source_lang
        self.target_lang = target_lang
        self._glossary = dict(glossary or {})
        self._context: deque[tuple[str, str]] = deque(maxlen=max(0, context_turns))
        self._cache: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._cache_max_size = cache_max_size
        self.debounce_s = debounce_s
        self.timeout_s = timeout_s
        self._fallback = fallback
        self._segmenter = IncrementalSentenceSegmenter()
        self._pre_generation = 0

    def configure(self, *, source_lang: str | None = None, target_lang: str | None = None) -> None:
        if source_lang is not None:
            self.source_lang = source_lang
        if target_lang is not None:
            self.target_lang = target_lang
        self.reset_utterance()

    def reset_utterance(self) -> None:
        self._pre_generation += 1
        self._segmenter.reset()

    def clear_history(self) -> None:
        self._context.clear()
        self.reset_utterance()

    def _effective_source_lang(self, text: str) -> str:
        if self.source_lang.lower() == "auto":
            return detect_language(text)
        return self.source_lang

    def _build_prompt(self, text: str, src_lang: str, dst_lang: str, *, is_partial: bool) -> str:
        src_name = _LANG_NAMES.get(src_lang, src_lang)
        dst_name = _LANG_NAMES.get(dst_lang, dst_lang)
        lines = [
            f"Translate strictly from {src_name} to {dst_name}.",
            "Output ONLY the translation with no notes, explanations, or continuation.",
            "Preserve all numbers, amounts, currencies, dates, and technical identifiers exactly.",
        ]
        if is_partial:
            lines.append("The input is an incomplete live caption; translate only what is spoken so far.")
        if self._glossary:
            terms = "; ".join(f"{k} => {v}" for k, v in list(self._glossary.items())[:24])
            lines.append(f"Glossary: {terms}.")
        if self._context:
            recent = " | ".join(f"{s} -> {t}" for s, t in self._context)
            lines.append(f"Previous context (for pronoun/term consistency only): {recent}")
        lines.append(f"Input: {text}")
        return "\n".join(lines)

    def _cache_get(self, key: tuple[str, str, str]) -> str | None:
        val = self._cache.get(key)
        if val is not None:
            self._cache.move_to_end(key)
        return val

    def _cache_put(self, key: tuple[str, str, str], value: str) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_max_size:
            self._cache.popitem(last=False)

    async def translate_text(
        self,
        text: str,
        *,
        is_partial: bool = False,
        use_cache: bool = True,
    ) -> TranslationUpdate:
        """Translate one text segment via cache, primary LLM, or optional fallback."""
        clean = text.strip()
        src_lang = self._effective_source_lang(clean)
        if not clean:
            return TranslationUpdate(
                src_lang, self.target_lang, "", "", not is_partial, is_partial, 0.0, False
            )

        key = (src_lang, self.target_lang, clean)
        if use_cache:
            cached = self._cache_get(key)
            if cached is not None:
                return TranslationUpdate(
                    src_lang,
                    self.target_lang,
                    clean,
                    cached,
                    not is_partial,
                    is_partial,
                    0.0,
                    True,
                )

        t0 = time.perf_counter()
        translated = ""
        if self._llm is not None:
            prompt = self._build_prompt(clean, src_lang, self.target_lang, is_partial=is_partial)
            try:
                async def _collect() -> str:
                    assert self._llm is not None
                    parts: list[str] = []
                    async for delta in self._llm.stream(prompt):
                        parts.append(delta)
                    return "".join(parts).strip()

                translated = await asyncio.wait_for(_collect(), timeout=self.timeout_s)
            except Exception:
                translated = ""

        if not translated and self._fallback is not None:
            try:
                translated = (await self._fallback(clean, src_lang, self.target_lang)).strip()
            except Exception:
                translated = ""

        if not translated:
            translated = clean
        elif use_cache and not is_partial:
            self._cache_put(key, translated)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TranslationUpdate(
            source_lang=src_lang,
            target_lang=self.target_lang,
            source_text=clean,
            translated_text=translated,
            is_final=not is_partial,
            is_pre_translation=is_partial,
            latency_ms=latency_ms,
            from_cache=False,
        )

    async def pre_translate(self, partial_text: str) -> TranslationUpdate | None:
        """Debounced speculative translation for live subtitles; drops stale outputs."""
        clean = partial_text.strip()
        if len(clean) < 2:
            return None
        self._pre_generation += 1
        gen = self._pre_generation
        if self.debounce_s > 0:
            await asyncio.sleep(self.debounce_s)
            if gen != self._pre_generation:
                return None
        update = await self.translate_text(clean, is_partial=True, use_cache=True)
        if gen != self._pre_generation:
            return None
        return update

    async def commit_and_translate(
        self,
        cumulative_text: str,
        *,
        force_final: bool = False,
    ) -> tuple[TranslationUpdate, ...]:
        """Commit stable clauses and translate each sequentially with rolling context."""
        if force_final:
            self._pre_generation += 1
        seg = self._segmenter.push(cumulative_text, force_final=force_final)
        updates: list[TranslationUpdate] = []
        for clause in seg.stable:
            upd = await self.translate_text(clause, is_partial=False, use_cache=True)
            self._context.append((clause, upd.translated_text))
            updates.append(upd)
        return tuple(updates)
