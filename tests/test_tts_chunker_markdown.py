"""Tests for dual-track SentenceChunker, decimal/abbreviation lookahead, Markdown-aware cleaning, and backpressure."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from open_voice_agent.config import VoiceConfig
from open_voice_agent.llm import SentenceChunker, clean_for_speech
from open_voice_agent.session import VoiceSession
from open_voice_agent.vad import SileroVad


def test_decimal_and_version_lookahead_across_streaming_deltas() -> None:
    chunker = SentenceChunker(first_min_chars=2, first_max_chars=20, next_soft_chars=30)
    # Streaming delta stops right at "3." — must NOT cut prematurely
    assert chunker.feed("全程约 3.") == []
    out2 = chunker.feed("5 公里。从人才公园出发")
    assert out2 == ["全程约 3.5 公里。"]
    out3 = chunker.feed("，沿步道走。")
    assert out3 == ["从人才公园出发，沿步道走。"]
    assert chunker.flush() == ""


def test_version_and_english_abbreviation_lookahead() -> None:
    chunker = SentenceChunker(first_min_chars=2, first_max_chars=30, next_soft_chars=40)
    assert chunker.feed("Upgrade to v2.") == []
    out = chunker.feed("0 now. Ask Dr. Smith vs. Bob about it.")
    assert out[0] == "Upgrade to v2.0 now."
    assert out[1] == "Ask Dr. Smith vs. Bob about it."
    assert chunker.flush() == ""


def test_dual_track_first_short_cut_vs_natural_window() -> None:
    deltas = ["全程约 3.", "5 公里。", "从人才公园出发，", "沿步道走，", "过桥后左转。"]

    eager = SentenceChunker(first_min_chars=2, first_max_chars=14, next_soft_chars=40, first_short_cut=True)
    eager_batches = [eager.feed(d) for d in deltas]
    eager_tail = eager.flush()

    natural = SentenceChunker(first_min_chars=2, first_max_chars=14, next_soft_chars=40, first_short_cut=False)
    natural_batches = [natural.feed(d) for d in deltas]
    natural_tail = natural.flush()

    # With first_short_cut=True, first sentence emits on delta 2 ("5 公里。"), and subsequent clauses merge cleanly
    assert eager_batches[1] == ["全程约 3.5 公里。"]
    assert eager_batches[2] == []  # holds comma under larger post-first window (40)
    assert eager_batches[4] == ["从人才公园出发，沿步道走，过桥后左转。"]
    assert eager_tail == ""

    # With first_short_cut=False on a comma-only opening, it waits until sentence break
    comma_deltas = ["你好，", "今天天气不错，", "我们去散步吧。"]
    c_eager = SentenceChunker(first_min_chars=2, first_max_chars=14, next_soft_chars=40, first_short_cut=True)
    c_nat = SentenceChunker(first_min_chars=2, first_max_chars=14, next_soft_chars=40, first_short_cut=False)
    assert c_eager.feed(comma_deltas[0]) == ["你好，"]
    assert c_nat.feed(comma_deltas[0]) == []
    assert c_nat.feed(comma_deltas[1]) == []
    assert c_nat.feed(comma_deltas[2]) == ["你好，今天天气不错，我们去散步吧。"]
    assert natural_batches[1] == ["全程约 3.5 公里。"]
    assert natural_tail == ""


def test_markdown_table_placeholder_and_same_batch_post_table_prose() -> None:
    chunker = SentenceChunker(first_min_chars=2, first_max_chars=20, next_soft_chars=30)
    out = []
    out.extend(chunker.feed("路线如下：\n"))
    out.extend(chunker.feed("| 路段 | 距离 |\n| --- | --- |\n| 起点 | 1.5km |\n过桥后左转。"))
    tail = chunker.flush()
    if tail:
        out.append(tail)

    assert out[0] == "路线如下："
    assert out[1] == "可以在对话中查看表格内容。"
    # Post-table prose in the SAME batch must be emitted immediately, not dropped or stuck
    assert out[2] == "过桥后左转。"
    assert "|" not in "".join(out)
    assert "---" not in "".join(out)


def test_markdown_code_fence_and_streaming_link() -> None:
    chunker = SentenceChunker(first_min_chars=2, first_max_chars=24, next_soft_chars=30)
    out = []
    out.extend(chunker.feed("从[人才公园](https://maps.example"))
    assert out == []  # holds unclosed markdown link
    out.extend(chunker.feed(".com/park)出发。\n```python\nprint('hello')\n```\n直接往前走。"))
    tail = chunker.flush()
    if tail:
        out.append(tail)

    assert out[0] == "从人才公园出发。"
    assert out[1] == "可以在对话中查看代码内容。"
    assert out[2] == "直接往前走。"
    assert "https://" not in "".join(out)
    assert "print" not in "".join(out)
    assert clean_for_speech("| a | b |\n---\nhello") == "a b hello"


def test_e2e_voice_session_streaming_chunker_and_backpressure() -> None:
    class _FakeAsr:
        async def send_audio(self, _pcm: bytes) -> None:
            pass

        async def finish(self) -> str:
            return ""

        async def reset(self) -> None:
            pass

        async def close(self) -> None:
            pass

    class _FakeLlm:
        async def stream_chat(self, _msgs: list[dict[str, Any]]) -> AsyncIterator[str]:
            for delta in [
                "全程约 **3.",
                "5 公里**。\n| 路段 | 耗时 |\n|---|---|\n| 步道 | 20分钟 |\n过桥后左转。",
                "沿湖直行即可。",
            ]:
                yield delta

        async def close(self) -> None:
            pass

    class _SlowTts:
        def __init__(self) -> None:
            self.seen: list[str] = []

        async def synthesize_stream(self, _tid: str, chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
            async for clause in chunks:
                self.seen.append(clause)
                await asyncio.sleep(0.01)
                yield b"\x01\x02" * 64

        async def close(self) -> None:
            pass

    async def _run() -> None:
        events: list[dict[str, Any]] = []

        async def send_json(p: dict[str, Any]) -> None:
            events.append(p)

        async def send_bytes(_b: bytes) -> None:
            pass

        # Small bounded queue exercises backpressure without deadlocking
        cfg = VoiceConfig(vad_model_path="", tts_clause_queue_size=1, first_clause_short_cut=True)
        tts = _SlowTts()
        sess = VoiceSession(
            cfg,
            send_json,
            send_bytes,
            vad=SileroVad(""),
            asr=_FakeAsr(),  # type: ignore[arg-type]
            llm=_FakeLlm(),  # type: ignore[arg-type]
            tts=tts,  # type: ignore[arg-type]
        )
        await sess.start()
        await sess.handle_text("帮我规划散步路线")
        for _ in range(50):
            if any(e.get("type") == "assistant_done" for e in events):
                break
            await asyncio.sleep(0.02)
        await sess.close()

        assert tts.seen == [
            "全程约 3.5 公里。",
            "可以在对话中查看表格内容。",
            "过桥后左转。",
            "沿湖直行即可。",
        ]

    asyncio.run(_run())


def test_streaming_markdown_link_no_url_leak_and_preserves_label() -> None:
    """Streaming [label](url) in small SSE chunks must keep label and never leak URL fragments."""
    samples = [
        ("详情请看[架构文档](https://example.test/docs/v2)了解完整设计。", "架构文档"),
        ("行内代码 `pip install turnpilot` 和链接 [仓库](https://example.test/repo) 都在这里。", "仓库"),
    ]
    for text, expected_label in samples:
        chunker = SentenceChunker()
        out: list[str] = []
        for i in range(0, len(text), 4):
            out.extend(chunker.feed(text[i : i + 4]))
        if tail := chunker.flush():
            out.append(tail)
        joined = " ".join(out)
        assert expected_label in joined, f"Missing label {expected_label!r} in {joined!r}"
        assert "example.test" not in joined, f"URL leaked in {joined!r}"
        assert "http" not in joined.lower(), f"Scheme leaked in {joined!r}"
