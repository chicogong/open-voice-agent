"""Unit tests for simultaneous interpretation, pre-translation, low-latency chunking, and VAD profiles."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from open_voice_agent.cli_parser import build_parser
from open_voice_agent.interpreter import (
    IncrementalSentenceSegmenter,
    SimultaneousTranslator,
    detect_language,
)
from open_voice_agent.protocol import (
    BrowserProtocolError,
    FeatureStatus,
    InterruptMessage,
    PcmFormat,
    ReadyMessage,
    SetModeMessage,
    TranslationMessage,
    VadFormat,
    parse_control_message,
)
from open_voice_agent.transport.config import BrowserServerConfig
from open_voice_agent.tts.sentences import SentenceBuffer
from open_voice_agent.vad.profiles import get_vad_profile


class _FakeTranslatorLlm:
    def __init__(self, responses: dict[str, str] | None = None, *, delay_s: float = 0.0, fail: bool = False) -> None:
        from open_voice_agent.runtime.providers import CancellationMode, ProviderCapabilities, ProviderStage

        self.capabilities = ProviderCapabilities(
            stage=ProviderStage.LLM,
            streaming_input=False,
            streaming_output=True,
            cancellation=CancellationMode.COOPERATIVE,
        )
        self.responses = responses or {}
        self.delay_s = delay_s
        self.fail = fail
        self.prompts: list[str] = []

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        self.prompts.append(prompt)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("llm offline")
        target_line = prompt.splitlines()[-1] if prompt else ""
        for key, value in self.responses.items():
            if key in target_line:
                yield value
                return
        yield "translated"


def test_sentence_buffer_first_clause_fast_split() -> None:
    with pytest.raises(ValueError, match="first_clause_min_chars"):
        SentenceBuffer(first_clause_min_chars=0)

    buf = SentenceBuffer(max_chars=80, first_clause_min_chars=6)
    # Short comma (<6 chars) waits; longer comma (>=6 chars) emits immediately for low TTFA.
    assert buf.push("好的，北京今天天气晴朗，") == ("好的，北京今天天气晴朗，",)
    # After first clause, second comma waits for full sentence ending.
    assert buf.push("最高温度五度，微风") == ()
    assert buf.push("吹拂。") == ("最高温度五度，微风吹拂。",)
    # flush resets first-clause flag for next turn.
    assert buf.flush() is None
    assert buf.push("没问题，我马上查，") == ("没问题，我马上查，",)
    assert buf.flush() is None


def test_vad_fast_and_noisy_profiles() -> None:
    fast = get_vad_profile("fast")
    noisy = get_vad_profile("noisy")
    resp = get_vad_profile("responsive")
    assert fast.config.end_silence_ms < resp.config.end_silence_ms < noisy.config.end_silence_ms
    assert noisy.config.min_snr_db is not None and resp.config.min_snr_db is not None
    assert noisy.config.min_snr_db > resp.config.min_snr_db
    with pytest.raises(ValueError, match="unknown VAD profile"):
        get_vad_profile("nonexistent")


def test_incremental_sentence_segmenter_dedup_and_flush() -> None:
    with pytest.raises(ValueError, match="min_clause_chars"):
        IncrementalSentenceSegmenter(min_clause_chars=0)
    with pytest.raises(ValueError, match="max_chars"):
        IncrementalSentenceSegmenter(min_clause_chars=10, max_chars=5)

    seg = IncrementalSentenceSegmenter(min_clause_chars=6, max_chars=30)
    assert seg.push("   ").stable == ()
    r1 = seg.push("我们今天先看延迟，再看")
    assert r1.stable == ("我们今天先看延迟",) or r1.stable == ("我们今天先看延迟，",)
    assert r1.unstable == "再看"
    # Repeated cumulative prefix with minor punctuation jitter is stripped without duplicating.
    r2 = seg.push("我们今天先看延迟, 再看并发指标。")
    assert r2.stable == ("再看并发指标。",)
    assert r2.unstable == ""
    # force_final flushes tail cleanly.
    r3 = seg.push("谢谢大家", force_final=True)
    assert r3.stable == ("谢谢大家",)
    # max_chars splits safely on separator.
    r4 = seg.push("这是一段很长没有句号也没有逗号的测试文本用于验证安全切分长度上限的逻辑触发")
    assert len(r4.stable) >= 1
    seg.reset()


def test_detect_language_and_simultaneous_translator() -> None:
    assert detect_language("こんにちは") == "ja-JP"
    assert detect_language("안녕하세요") == "ko-KR"
    assert detect_language("今天天气不错") == "zh-CN"
    assert detect_language("hello world") == "en-US"

    with pytest.raises(ValueError, match="cache_max_size"):
        SimultaneousTranslator(None, cache_max_size=0)
    with pytest.raises(ValueError, match="debounce_s"):
        SimultaneousTranslator(None, debounce_s=-1)
    with pytest.raises(ValueError, match="timeout_s"):
        SimultaneousTranslator(None, timeout_s=0)

    async def _run() -> None:
        llm = _FakeTranslatorLlm(
            responses={
                "价格是 128 元。": "The price is 128 RMB.",
                "你好世界": "Hello world",
                "再见。": "Goodbye.",
            }
        )
        tr = SimultaneousTranslator(
            llm,
            source_lang="auto",
            target_lang="en-US",
            glossary={"Open Voice Agent": "OVA"},
            context_turns=2,
            cache_max_size=2,
            debounce_s=0.01,
        )
        # Short partial skipped
        assert await tr.pre_translate("a") is None
        pre = await tr.pre_translate("你好世界")
        assert pre is not None and pre.is_pre_translation is True and pre.translated_text == "Hello world"

        # Commit stable sentence and verify rolling context + glossary + exact number guardrail prompt
        out1 = await tr.commit_and_translate("价格是 128 元。", force_final=True)
        assert len(out1) == 1 and out1[0].translated_text == "The price is 128 RMB."
        assert "Glossary: Open Voice Agent => OVA." in llm.prompts[-1]
        assert "Preserve all numbers" in llm.prompts[-1]

        # Cache hit on exact repeat
        cached = await tr.translate_text("价格是 128 元。", is_partial=False)
        assert cached.from_cache is True and cached.latency_ms == 0.0

        # Context included in subsequent call
        out2 = await tr.commit_and_translate("再见。", force_final=True)
        assert out2[0].translated_text == "Goodbye."
        assert "Previous context" in llm.prompts[-1]

        tr.configure(source_lang="zh-CN", target_lang="ja-JP")
        tr.clear_history()

        # Fallback used when primary LLM fails
        async def fallback(text: str, src: str, dst: str) -> str:
            return f"[FB]{text}"

        tr_fb = SimultaneousTranslator(_FakeTranslatorLlm(fail=True), fallback=fallback)
        fb_upd = await tr_fb.translate_text("测试降级", is_partial=False)
        assert fb_upd.translated_text == "[FB]测试降级"

        # Falls back to original text if both fail
        tr_none = SimultaneousTranslator(_FakeTranslatorLlm(fail=True))
        raw_upd = await tr_none.translate_text("原文保底", is_partial=False)
        assert raw_upd.translated_text == "原文保底"

        # Stale pre_translate is discarded when a newer generation starts
        slow_tr = SimultaneousTranslator(_FakeTranslatorLlm(delay_s=0.05), debounce_s=0.03)
        t1 = asyncio.create_task(slow_tr.pre_translate("旧句子"))
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(slow_tr.pre_translate("新句子"))
        res1, res2 = await asyncio.gather(t1, t2)
        assert res1 is None
        assert res2 is not None

        # Empty text, cache eviction, and failing fallback paths
        empty_upd = await tr.translate_text("   ")
        assert empty_upd.translated_text == ""
        assert await tr.commit_and_translate("已提交", force_final=True)
        await tr.translate_text("A。", is_partial=False)
        await tr.translate_text("B。", is_partial=False)
        await tr.translate_text("C。", is_partial=False)

        async def bad_fallback(text: str, src: str, dst: str) -> str:
            raise RuntimeError("fb down")

        tr_bad_fb = SimultaneousTranslator(None, fallback=bad_fallback)
        bad_upd = await tr_bad_fb.translate_text("保底原文")
        assert bad_upd.translated_text == "保底原文"

    asyncio.run(_run())


def test_segmenter_jitter_and_already_committed() -> None:
    seg = IncrementalSentenceSegmenter(min_clause_chars=4, max_chars=20)
    assert seg.push("你好世界。").stable == ("你好世界。",)
    # Re-sending exact committed prefix returns empty even on force_final
    assert seg.push("你好世界。", force_final=True).stable == ()
    # Divergent revision after prefix still yields remaining text
    assert seg.push("你好，全新一句话。").stable == ("你好，全新一句话。",)


def test_protocol_config_and_cli_for_mode_and_vad() -> None:
    assert parse_control_message({"type": "interrupt"}) == InterruptMessage()
    assert parse_control_message(
        {"type": "set_mode", "mode": "interpreter", "source_lang": "zh-CN", "target_lang": "en-US"}
    ) == SetModeMessage("interpreter", "zh-CN", "en-US")
    with pytest.raises(BrowserProtocolError, match="mode"):
        parse_control_message({"type": "set_mode", "mode": "invalid"})

    ready = ReadyMessage(
        input=PcmFormat(48_000, 1, 2),
        vad=VadFormat(16_000, 1, 512, 32),
        asr=FeatureStatus(True),
        llm=FeatureStatus(True),
        tts=FeatureStatus(True),
        vad_profile="fast",
        mode="interpreter",
    ).as_dict()
    assert ready["vad_profile"] == "fast"
    assert ready["mode"] == "interpreter"

    msg = TranslationMessage(1, "zh-CN", "en-US", "你好", "Hello", False, True, 42.5).as_dict()
    assert msg["type"] == "translation" and msg["is_pre_translation"] is True

    with pytest.raises(ValueError, match="vad_profile"):
        BrowserServerConfig(vad_profile="bad")
    with pytest.raises(ValueError, match="mode"):
        BrowserServerConfig(mode="bad")

    args = build_parser().parse_args(
        [
            "browser",
            "--mock",
            "--vad-profile",
            "fast",
            "--mode",
            "interpreter",
            "--source-lang",
            "zh-CN",
            "--target-lang",
            "ja-JP",
        ]
    )
    assert args.vad_profile == "fast"
    assert args.mode == "interpreter"
    assert args.target_lang == "ja-JP"


def test_browser_ws_set_mode_interrupt_and_health_metadata() -> None:
    import aiohttp
    from aiohttp import web

    from open_voice_agent.transport.browser import create_browser_app

    async def _run() -> None:
        llm = _FakeTranslatorLlm(responses={"你好世界": "Hello world"})
        app = create_browser_app(
            model_factory=lambda: type("_M", (), {"probability": lambda self, f: 0.0, "reset": lambda self: None})(),
            llm_provider=llm,
            vad_profile="fast",
            mode="interpreter",
            source_lang="zh-CN",
            target_lang="en-US",
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            sockets = site._server.sockets
            assert sockets
            port = sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            async with aiohttp.ClientSession() as client:
                async with client.get(f"{url}/health") as resp:
                    health = await resp.json()
                    assert health["vad_profile"] == "fast"
                    assert health["session_mode"] == "interpreter"
                async with client.ws_connect(f"{url}/ws/vad") as ws:
                    await ws.send_json(
                        {"type": "hello", "protocol_version": 1, "sample_rate": 16000, "channels": 1, "sample_width": 2}
                    )
                    ready = await ws.receive_json()
                    assert ready["type"] == "ready"
                    assert ready["vad_profile"] == "fast" and ready["mode"] == "interpreter"
                    await ws.send_json(
                        {"type": "set_mode", "mode": "conversation", "source_lang": "en-US", "target_lang": "zh-CN"}
                    )
                    updated = await ws.receive_json()
                    assert updated["type"] == "mode_updated" and updated["mode"] == "conversation"
                    await ws.send_json({"type": "interrupt"})
                    await ws.send_json({"type": "stop"})
                    stopped = await ws.receive_json()
                    assert stopped["type"] == "stopped"
        finally:
            await runner.cleanup()

    asyncio.run(_run())
