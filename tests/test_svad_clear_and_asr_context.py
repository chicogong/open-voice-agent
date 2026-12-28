"""Tests for empty-final clear-screen protocol, bounded SVAD veto, and parallel ASR context hints."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from open_voice_agent.asr import resolve_asr_context_hints
from open_voice_agent.config import VoiceConfig
from open_voice_agent.session import VoiceSession, extract_recent_context_sentences


@dataclass(slots=True)
class _VadEv:
    kind: str
    prob: float = 0.9
    pcm: bytes = b"\x00\x01" * 160


class _ScriptedVad:
    def __init__(self, events: list[_VadEv]) -> None:
        self._events = list(events)
        self.silence_frames = 10

    def process(self, pcm_16k: bytes, *, silence_frames_override: int | None = None) -> list[_VadEv]:
        return self._events


class _FakeAsr:
    def __init__(self, final_text: str, partial_text: str = "") -> None:
        self.final_text = final_text
        self.partial_text = partial_text
        self.context_calls: list[tuple[list[str], list[str]]] = []
        self.reset_count = 0
        self.on_partial: Any = None

    async def configure_context(
        self,
        *,
        hotwords: list[str] | None = None,
        context_sentences: list[str] | None = None,
    ) -> bool:
        self.context_calls.append((list(hotwords or []), list(context_sentences or [])))
        return True

    async def send_audio(self, pcm_16k: bytes) -> None:
        if self.partial_text and self.on_partial is not None:
            text = self.partial_text
            self.partial_text = ""
            await self.on_partial(text)

    async def finish(self) -> str:
        return self.final_text

    async def reset(self) -> None:
        self.reset_count += 1

    async def close(self) -> None:
        return None


class _FakeLlm:
    def __init__(self, reply: str = "好的，已收到。") -> None:
        self.reply = reply
        self.calls = 0

    async def stream_chat(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.calls += 1
        yield self.reply

    async def close(self) -> None:
        return None


class _FakeTts:
    sample_rate = 24_000

    async def synthesize_stream(self, turn_key: str, texts: AsyncIterator[str]) -> AsyncIterator[bytes]:
        async for _ in texts:
            yield b"\x01\x00" * 240

    async def close(self) -> None:
        return None


def test_extract_recent_context_sentences_filters_errors_and_takes_first_sentence() -> None:
    history = [
        {"role": "user", "content": "介绍一下 CosyVoice"},
        {"role": "assistant", "content": "CosyVoice 支持流式语音合成。后续还可以微调音色。"},
        {"role": "assistant", "content": "本地 Ollama (11434) 未启动：请检查服务。"},
        {"role": "assistant", "content": "没听清，请再说一遍。"},
        {"role": "assistant", "content": "TurnPilot 负责全双工轮次仲裁！延迟很低。"},
    ]
    out = extract_recent_context_sentences(history, max_sentences=3, max_chars=80)
    assert out == ["CosyVoice 支持流式语音合成", "TurnPilot 负责全双工轮次仲裁"]


def test_resolve_asr_context_hints_parallel_and_single_branch_degradation() -> None:
    async def _run() -> None:
        async def ok_hotwords() -> list[str]:
            await asyncio.sleep(0.01)
            return ["TurnPilot", "CosyVoice", "TurnPilot"]

        async def failing_context() -> list[str]:
            raise RuntimeError("context service unavailable")

        hw, ctx, errors = await resolve_asr_context_hints(ok_hotwords, failing_context, timeout_ms=100)
        assert hw == ["TurnPilot", "CosyVoice"]
        assert ctx == []
        assert errors == {"context": "RuntimeError"}



    asyncio.run(_run())
def test_noise_utterance_after_partial_emits_clear_transcript_and_skips_llm() -> None:
    async def _run() -> None:
        sent: list[dict[str, Any]] = []
        asr = _FakeAsr(final_text="嗯...", partial_text="嗯...")
        llm = _FakeLlm()
        vad = _ScriptedVad([_VadEv("speech_start"), _VadEv("speech_end")])

        async def _send_json(payload: dict[str, Any]) -> None:
            sent.append(payload)

        async def _send_bytes(data: bytes) -> None:
            return None

        sess = VoiceSession(
            VoiceConfig(mode="remote", enable_tools=False),
            _send_json,
            _send_bytes,
            vad=vad,
            asr=asr,
            llm=llm,
            tts=_FakeTts(),
        )
        asr.on_partial = sess._on_asr_partial

        await sess.handle_audio(b"\x00\x01" * 160)
        assert llm.calls == 0
        assert sess.state == "idle"
        clear_msgs = [m for m in sent if m.get("type") == "transcript" and m.get("clear") is True]
        assert len(clear_msgs) == 1
        assert clear_msgs[0]["text"] == ""
        assert clear_msgs[0]["final"] is True
        assert clear_msgs[0]["reason"] == "noise_utterance"
        await sess.close()



    asyncio.run(_run())
def test_svad_noise_veto_clears_background_speech_and_timeout_releases_normal_speech() -> None:
    async def _run() -> None:
        # Case 1: SVAD vetoes background TV speech within 200ms -> clear screen, no LLM turn.
        sent_veto: list[dict[str, Any]] = []
        asr_veto = _FakeAsr(final_text="今天的新闻联播内容", partial_text="今天的新闻")
        llm_veto = _FakeLlm()
        vad_veto = _ScriptedVad([_VadEv("speech_start"), _VadEv("speech_end")])

        async def _svad_reject(_text: str) -> bool:
            await asyncio.sleep(0.02)
            return True

        sess_veto = VoiceSession(
            VoiceConfig(mode="remote", enable_tools=False, svad_veto_wait_ms=200),
            lambda m: _append_async(sent_veto, m),
            _noop_bytes,
            vad=vad_veto,
            asr=asr_veto,
            llm=llm_veto,
            tts=_FakeTts(),
            svad_checker=_svad_reject,
        )
        asr_veto.on_partial = sess_veto._on_asr_partial
        await sess_veto.handle_audio(b"\x00\x01" * 160)
        assert llm_veto.calls == 0
        assert any(
            m.get("type") == "transcript" and m.get("clear") is True and m.get("reason") == "svad_noise_veto"
            for m in sent_veto
        )
        await sess_veto.close()

        # Case 2: Slow SVAD exceeds 80ms cap -> releases normal user speech without hanging.
        sent_ok: list[dict[str, Any]] = []
        asr_ok = _FakeAsr(final_text="帮我查一下明天天气", partial_text="帮我查一下")
        llm_ok = _FakeLlm()
        vad_ok = _ScriptedVad([_VadEv("speech_start"), _VadEv("speech_end")])

        async def _svad_slow(_text: str) -> bool:
            await asyncio.sleep(0.5)
            return True

        sess_ok = VoiceSession(
            VoiceConfig(mode="remote", enable_tools=False, svad_veto_wait_ms=80),
            lambda m: _append_async(sent_ok, m),
            _noop_bytes,
            vad=vad_ok,
            asr=asr_ok,
            llm=llm_ok,
            tts=_FakeTts(),
            svad_checker=_svad_slow,
        )
        asr_ok.on_partial = sess_ok._on_asr_partial
        t0 = time.perf_counter()
        await sess_ok.handle_audio(b"\x00\x01" * 160)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if sess_ok._active_task is not None:
            await sess_ok._active_task
        assert elapsed_ms < 250.0
        assert llm_ok.calls == 1
        assert any(
            m.get("type") == "transcript" and m.get("final") is True and m.get("text") == "帮我查一下明天天气"
            for m in sent_ok
        )
        await sess_ok.close()



    asyncio.run(_run())
def test_session_injects_asr_hotwords_and_context_in_parallel_without_blocking() -> None:
    async def _run() -> None:
        sent: list[dict[str, Any]] = []
        asr = _FakeAsr(final_text="")

        async def _hw_provider() -> list[str]:
            return ["WorkDeck", "TurnPilot"]

        async def _ctx_timeout() -> list[str]:
            await asyncio.sleep(0.3)
            return ["不会返回"]

        sess = VoiceSession(
            VoiceConfig(mode="remote", enable_tools=False, asr_context_timeout_ms=50),
            lambda m: _append_async(sent, m),
            _noop_bytes,
            vad=_ScriptedVad([]),
            asr=asr,
            llm=_FakeLlm(),
            tts=_FakeTts(),
            hotwords_provider=_hw_provider,
            context_provider=_ctx_timeout,
        )
        await sess.start()
        assert sess._context_inject_task is not None
        await sess._context_inject_task
        assert len(asr.context_calls) == 1
        assert asr.context_calls[0] == (["WorkDeck", "TurnPilot"], [])
        await sess.close()

    asyncio.run(_run())

async def _append_async(bucket: list[dict[str, Any]], payload: dict[str, Any]) -> None:
    bucket.append(payload)


async def _noop_bytes(_data: bytes) -> None:
    return None
