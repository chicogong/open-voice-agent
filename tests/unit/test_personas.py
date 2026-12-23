"""Tests for built-in voice personas, browser persona hot-switching, and ASR normalization."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import pytest

from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.asr.sherpa import _normalize_transcript
from open_voice_agent.personas import DEFAULT_PERSONA_ID, get_persona, list_personas
from open_voice_agent.protocol import (
    BrowserProtocolError,
    SetPersonaMessage,
    parse_control_message,
    parse_hello_message,
)
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.providers import CancellationMode, ProviderCapabilities, ProviderStage
from open_voice_agent.runtime.turn_bridge import LocalRuleTurnEngine
from open_voice_agent.transport.browser import create_browser_app
from open_voice_agent.vad.frame import PcmFrame


def test_builtin_personas_contract() -> None:
    personas = list_personas()
    assert len(personas) == 8
    ids = [p.id for p in personas]
    assert len(set(ids)) == 8
    assert DEFAULT_PERSONA_ID in ids
    assert {"interpreter", "concierge", "briefing"}.issubset(ids)
    for persona in personas:
        public = persona.as_public_dict()
        assert "system_prompt" not in public
        assert public["id"] == persona.id
        assert public["default_mode"] in {"conversation", "interpreter"}
        assert public["vad_profile"] in {"responsive", "fast", "noisy"}
        assert persona.system_prompt.strip()
        assert persona.greeting.strip()
        assert persona.tts_speed > 0


def test_get_persona_lookup_and_errors() -> None:
    assert get_persona(None).id == DEFAULT_PERSONA_ID
    assert get_persona(None).name == "小O"
    assert all(p.greeting.strip() and p.farewell.strip() for p in list_personas())
    assert get_persona("INTERVIEWER").id == "interviewer"
    assert get_persona(" coach ").id == "coach"
    with pytest.raises(ValueError, match="unknown persona"):
        get_persona("nonexistent")


def test_protocol_persona_parsing() -> None:
    hello = parse_hello_message(
        {
            "type": "hello",
            "protocol_version": 1,
            "sample_rate": 16000,
            "channels": 1,
            "sample_width": 2,
            "persona": "interviewer",
        }
    )
    assert hello.persona == "interviewer"

    with pytest.raises(BrowserProtocolError, match="persona must be non-empty text"):
        parse_hello_message(
            {
                "type": "hello",
                "protocol_version": 1,
                "sample_rate": 16000,
                "channels": 1,
                "sample_width": 2,
                "persona": "   ",
            }
        )

    control = parse_control_message({"type": "set_persona", "persona": "coach"})
    assert control == SetPersonaMessage(persona="coach")


def test_sherpa_normalize_transcript_cjk_punctuation() -> None:
    assert _normalize_transcript("你好， 请用一句话介绍你自己。") == "你好，请用一句话介绍你自己。"
    assert _normalize_transcript("请问， 你好！ 谢谢？ 好的： 可以；") == "请问，你好！谢谢？好的：可以；"
    assert _normalize_transcript("Hello, world! How are you?") == "Hello, world! How are you?"


class _AlwaysSpeechVad:
    def __init__(self) -> None:
        self._frames = 0

    def reset(self) -> None:
        self._frames = 0

    def probability(self, frame: PcmFrame) -> float:
        self._frames += 1
        return 0.95 if self._frames <= 8 else 0.01


class _FakeAsrStream:
    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        return None

    def finish(self) -> TranscriptUpdate:
        return TranscriptUpdate("你好，请用一句话介绍你自己。", is_final=True)

    def reset(self) -> None:
        pass


@dataclass
class _FakeLlm:
    prompts: list[str] = field(default_factory=list)
    system_prompt: str = "initial"
    capabilities: ProviderCapabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    async def stream(self, transcript: str) -> AsyncIterator[str]:
        self.prompts.append(self.system_prompt)
        yield f"[{self.system_prompt[:8]}] ok"


@dataclass
class _FakeTts:
    voices: list[tuple[int, float]] = field(default_factory=list)
    speaker_id: int = 30
    speed: float = 1.0
    num_speakers: int = 103
    capabilities: ProviderCapabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        self.voices.append((self.speaker_id, self.speed))
        yield AudioFrame(
            round_id=round_id,
            frame_id=f"{round_id}-1",
            payload=b"\x00\x00" * 240,
            duration_ms=10,
            text=text,
            sample_rate=24_000,
        )


def test_browser_personas_endpoint_and_normal_turn_decision() -> None:
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer

    async def scenario() -> None:
        llm = _FakeLlm()
        tts = _FakeTts()
        app = create_browser_app(
            model_factory=_AlwaysSpeechVad,
            asr_factory=_FakeAsrStream,
            llm_provider=llm,
            tts_provider=tts,
            turn_engine_factory=LocalRuleTurnEngine,
        )
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/api/personas")
            assert resp.status == 200
            data = await resp.json()
            assert data["default"] == DEFAULT_PERSONA_ID
            assert len(data["personas"]) == 8

            async with client.ws_connect("/ws/vad") as ws:
                await ws.send_json(
                    {
                        "type": "hello",
                        "protocol_version": 1,
                        "sample_rate": 16000,
                        "channels": 1,
                        "sample_width": 2,
                        "persona": "interviewer",
                    }
                )
                ready = await ws.receive_json()
                assert ready["type"] == "ready"
                assert llm.system_prompt == "initial"
                assert tts.speaker_id == 30

                await ws.send_json({"type": "set_persona", "persona": "coach"})
                updated = await ws.receive_json()
                assert updated["type"] == "persona_updated"
                assert updated["persona"]["id"] == "coach"
                # A second browser choosing another role must not change the first.
                async with client.ws_connect("/ws/vad") as other:
                    await other.send_json({
                        "type": "hello", "protocol_version": 1, "sample_rate": 16000,
                        "channels": 1, "sample_width": 2, "persona": "interviewer",
                    })
                    assert (await other.receive_json())["type"] == "ready"

                # Send 8 speech frames + 20 silence frames to trigger speech_start -> speech_end
                loud = b"\x00\x20" * 512
                quiet = b"\x00\x00" * 512
                for _ in range(8):
                    await ws.send_bytes(loud)
                for _ in range(25):
                    await ws.send_bytes(quiet)

                messages: list[dict[str, object]] = []
                for _ in range(40):
                    try:
                        msg = await asyncio.wait_for(ws.receive_json(), timeout=0.4)
                    except TimeoutError:
                        break
                    messages.append(msg)
                    if tts.voices and any(m.get("type") == "assistant" and m.get("is_final") for m in messages):
                        break

                types = [m["type"] for m in messages]
                coach = get_persona("coach")
                assert llm.prompts == [coach.system_prompt]
                assert tts.voices == [(coach.tts_speaker, coach.tts_speed)]
                assert llm.system_prompt == "initial"
                assert "turn_decision" in types
                assert "transcript" in types
                assert "assistant" in types
                await ws.send_json({"type": "stop"})

    asyncio.run(scenario())
    assert aiohttp is not None
