"""Unit tests for v0.5 trtc-ai VAD & barge-in capabilities.

Covers:
1. PendingTextBuffer + SemanticEagerness multi-ASR merge & timeout flush
2. BackchannelController + AgentSession TurnAction.BACKCHANNEL & ASR-cancel wiring
3. WebSocket runtime hot-update (update_vad_config) over live aiohttp /ws/vad
4. Vectorized AudioDRC + add_noise_listening (far-field boost, loud compression, stdlib parity)
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
from collections.abc import AsyncIterator

import pytest

from open_voice_agent.protocol import UpdateVadConfigMessage, parse_control_message
from open_voice_agent.runtime import (
    AgentSession,
    BackchannelConfig,
    BackchannelController,
    BackchannelCue,
    PendingTextBuffer,
    PendingTextConfig,
    SemanticEagerness,
    TurnAction,
    TurnDirective,
)
from open_voice_agent.runtime.events import SessionEvent
from open_voice_agent.runtime.providers import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.transport.browser import create_browser_app
from open_voice_agent.vad import (
    PCM_FRAME_MS,
    PCM_SAMPLES_PER_FRAME,
    AdaptiveVadConfig,
    AdaptiveVadPolicy,
    AudioDRC,
    AudioDrcConfig,
    DynamicSilenceConfig,
    PcmFrame,
)


def _tone_pcm(amplitude: int, samples: int = PCM_SAMPLES_PER_FRAME) -> bytes:
    return struct.pack(
        f"<{samples}h",
        *(int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / 16_000.0)) for i in range(samples)),
    )


def _pcm_rms(pcm: bytes) -> float:
    vals = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def test_pending_text_merges_cjk_and_flushes_by_eagerness_timeout() -> None:
    buf = PendingTextBuffer(
        PendingTextConfig(
            eagerness=SemanticEagerness.AUTO,
            high_timeout_ms=300,
            normal_timeout_ms=700,
            low_timeout_ms=1400,
            max_wait_ms=2500,
        )
    )
    # Hesitation tail ("嗯") stays buffered under WAIT and gets patient low_timeout_ms
    assert buf.push("嗯", now_ms=100, action=TurnAction.WAIT) is None
    assert buf.poll_timeout(900) is None  # 800ms < 1400ms low_timeout
    assert buf.push("我想问一下天气", now_ms=950, action=TurnAction.WAIT) is None
    assert buf.pending_text == "嗯我想问一下天气"  # no spurious space between CJK chars
    # After high_timeout_ms (300ms) for a non-hesitation complete phrase, poll flushes
    assert buf.poll_timeout(1260) == "嗯我想问一下天气"
    assert buf.segment_count == 0

    # Latin segments preserve single-space separation and COMMIT flushes immediately
    assert buf.push("hello", now_ms=2000, action=TurnAction.WAIT) is None
    assert buf.push("world", now_ms=2100, action=TurnAction.COMMIT) == "hello world"

    # Hard max_wait_ms cap flushes even if WAIT keeps arriving
    buf.update_eagerness(SemanticEagerness.LOW)
    assert buf.push("第一段", now_ms=0, action=TurnAction.WAIT) is None
    assert buf.push("第二段", now_ms=2600, action=TurnAction.WAIT) == "第一段第二段"


class _StubEngine:
    def __init__(self) -> None:
        self.next_action = TurnAction.BACKCHANNEL
        self.session_id = ""
        self.round_id = ""

    def begin_turn(self, session_id: str, round_id: str, *, now_ms: int) -> None:
        del now_ms
        self.session_id = session_id
        self.round_id = round_id

    def on_vad(self, now_ms: int, *, speech_active: bool, echo_likely: bool = False) -> None:
        del now_ms, speech_active, echo_likely

    def on_transcript(
        self, now_ms: int, text: str, *, is_final: bool = False, revision: int | None = None
    ) -> None:
        del now_ms, text, is_final, revision

    def on_semantic(
        self,
        now_ms: int,
        *,
        complete_probability: float,
        backchannel_probability: float = 0.0,
        clarification_probability: float = 0.0,
    ) -> None:
        del now_ms, complete_probability, backchannel_probability, clarification_probability

    def on_assistant_state(self, now_ms: int, *, speaking: bool, tool_running: bool = False) -> None:
        del now_ms, speaking, tool_running

    def evaluate(self, now_ms: int, *, input_backlogged: bool = False) -> TurnDirective:
        del input_backlogged
        return TurnDirective(
            session_id=self.session_id,
            round_id=self.round_id,
            action=self.next_action,
            reason="stub",
            decided_at_ms=now_ms,
            engine="stub",
        )


class _DummyLlm:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        yield f"ok:{prompt}"


def test_backchannel_triggers_with_cooldown_and_asr_cancels_on_continued_speech() -> None:
    async def _run() -> None:
        events: list[SessionEvent] = []
        triggered: list[BackchannelCue] = []
        cancelled: list[BackchannelCue] = []
        engine = _StubEngine()
        bc = BackchannelController(BackchannelConfig(cooldown_ms=2000, cues=("嗯", "好的")))
        session = AgentSession(
            session_id="bc-test",
            llm=_DummyLlm(),
            emit=events.append,
            turn_engine=engine,
            backchannel=bc,
            on_backchannel=triggered.append,
            on_backchannel_cancel=cancelled.append,
        )

        # 1. BACKCHANNEL triggers cue when idle
        engine.next_action = TurnAction.BACKCHANNEL
        await session.evaluate_turn(now_ms=1000, speech_active=True, transcript="嗯")
        assert len(triggered) == 1
        assert triggered[0].text == "嗯"
        assert bc.active_cue is not None

        # 2. Continued user speech (WAIT/COMMIT) triggers ASR-cancel immediately
        engine.next_action = TurnAction.WAIT
        await session.evaluate_turn(now_ms=1200, speech_active=True, transcript="其实我想说")
        assert len(cancelled) == 1
        assert cancelled[0].cue_id == triggered[0].cue_id
        assert bc.active_cue is None

        # 3. Within cooldown_ms (2000ms), another BACKCHANNEL is suppressed
        engine.next_action = TurnAction.BACKCHANNEL
        await session.evaluate_turn(now_ms=2500, speech_active=True, transcript="好的")
        assert len(triggered) == 1

        # 4. After cooldown_ms elapses, next cue in rotation fires
        await session.evaluate_turn(now_ms=3200, speech_active=True, transcript="明白")
        assert len(triggered) == 2
        assert triggered[1].text == "好的"

        await session.close()

    asyncio.run(_run())


def test_adaptive_vad_policy_hot_update_preserves_state() -> None:
    policy = AdaptiveVadPolicy(AdaptiveVadConfig(end_silence_ms=640))
    policy.update_config(
        end_silence_ms=320,
        dynamic_silence=DynamicSilenceConfig(
            points=((1000, -25.0), (4000, 50.0)),
            min_silence_ms=256,
            max_silence_ms=1024,
        ),
        update_dynamic_silence=True,
    )
    assert policy.config.end_silence_ms == 320
    assert policy.config.dynamic_silence is not None
    assert policy._effective_end_frames(500) == 256 // PCM_FRAME_MS
    assert policy._effective_end_frames(5000) == 480 // PCM_FRAME_MS


def test_ws_update_vad_config_control_message_over_live_aiohttp() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class _ConstantVad:
        def reset(self) -> None:
            pass

        def speech_probability(self, frame: PcmFrame) -> float:
            del frame
            return 0.1

    parsed = parse_control_message(
        {
            "type": "update_vad_config",
            "end_silence_ms": 480,
            "min_barge_in_frames": 4,
            "interruptible": False,
            "dynamic_silence": {"points": [[1000, -10], [4000, 30]], "min_silence_ms": 320, "max_silence_ms": 1280},
        }
    )
    assert isinstance(parsed, UpdateVadConfigMessage)
    assert parsed.end_silence_ms == 480
    assert parsed.min_barge_in_frames == 4
    assert parsed.interruptible is False

    async def _scenario() -> None:
        from aiohttp import web

        app = create_browser_app(model_factory=_ConstantVad)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as client:
                ws = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await ws.send_str(
                    json.dumps(
                        {
                            "type": "hello",
                            "protocol_version": 1,
                            "sample_rate": 16000,
                            "channels": 1,
                            "sample_width": 2,
                        }
                    )
                )
                assert (await ws.receive_json())["type"] == "ready"
                await ws.send_str(
                    json.dumps(
                        {
                            "type": "update_vad_config",
                            "end_silence_ms": 512,
                            "min_barge_in_frames": 5,
                            "interruptible": False,
                            "dynamic_silence": {
                                "points": [[1000, -15], [4000, 40]],
                                "min_silence_ms": 320,
                                "max_silence_ms": 1280,
                            },
                        }
                    )
                )
                ack = await ws.receive_json()
                assert ack["type"] == "vad_config_updated"
                assert ack["protocol_version"] == 1
                assert ack["vad_updated"] is True
                assert ack["end_silence_ms"] == 512
                assert ack["min_barge_in_frames"] == 5
                assert ack["dynamic_silence_enabled"] is True
                await ws.close()
        finally:
            await runner.cleanup()

    asyncio.run(_scenario())


def test_audio_drc_boosts_far_field_compresses_loud_and_supports_dither_noise() -> None:
    cfg = AudioDrcConfig(
        threshold_dbfs=-20.0,
        ratio=4.0,
        knee_db=6.0,
        makeup_gain_db=9.0,
        add_noise_listening=False,
    )
    drc_quiet = AudioDRC(cfg)
    quiet_pcm = _tone_pcm(amplitude=400)  # far-field quiet voice (~ -38 dBFS)
    out_quiet = drc_quiet.process_pcm(quiet_pcm)
    assert _pcm_rms(out_quiet) > _pcm_rms(quiet_pcm) * 2.0

    drc_loud = AudioDRC(cfg)
    loud_pcm = _tone_pcm(amplitude=18_000)  # loud near-field signal (~ -5 dBFS)
    for _ in range(5):
        out_loud = drc_loud.process_pcm(loud_pcm)
    # Loud signal is compressed (gain < makeup_linear ~2.8x; stays well below clipping distortion)
    assert _pcm_rms(out_loud) < _pcm_rms(loud_pcm) * 1.25

    # Stdlib path matches numpy path within 2 LSB
    drc_np = AudioDRC(cfg)
    drc_py = AudioDRC(cfg)
    np_out = drc_np.process_pcm(quiet_pcm)
    py_out = drc_py._process_stdlib(quiet_pcm)
    assert abs(_pcm_rms(np_out) - _pcm_rms(py_out)) < 2.0

    # Comfort listening noise adds bounded deterministic low-level dither to silence
    drc_noise = AudioDRC(AudioDrcConfig(add_noise_listening=True, noise_dbfs=-58.0, noise_seed=42))
    silence = b"\x00\x00" * PCM_SAMPLES_PER_FRAME
    noisy_out = drc_noise.process_pcm(silence)
    assert 5.0 < _pcm_rms(noisy_out) < 80.0
