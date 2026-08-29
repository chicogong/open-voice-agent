import asyncio
import base64
import json

import pytest

import open_voice_agent.transport.browser as browser_module
from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.protocol import parse_hello_message
from open_voice_agent.runtime import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.testing.fakes import FakeLLM, FakeTTS
from open_voice_agent.transport.browser import (
    BrowserVadSession,
    SpeechEndAction,
    SpeechFrameAction,
    SpeechStartAction,
    create_browser_app,
)
from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame


class EnergyModel:
    def probability(self, frame: PcmFrame) -> float:
        return 0.9 if frame.rms_dbfs > -30 else 0.01

    def reset(self) -> None:
        pass


class RecordingAsr:
    def __init__(self) -> None:
        self.sequences: list[int] = []

    def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
        self.sequences.append(frame.sequence)
        if len(self.sequences) == 2:
            return TranscriptUpdate("你", is_final=False)
        return None

    def finish(self) -> TranscriptUpdate:
        return TranscriptUpdate("你好", is_final=True)

    def reset(self) -> None:
        self.sequences.clear()


def _hello(**changes: object) -> dict[str, object]:
    message: dict[str, object] = {
        "type": "hello",
        "protocol_version": 1,
        "sample_rate": 16_000,
        "channels": 1,
        "sample_width": 2,
    }
    message.update(changes)
    return message


def _parsed_hello(**changes: object):
    return parse_hello_message(_hello(**changes))


def test_browser_session_emits_levels_and_endpoint_events() -> None:
    session = BrowserVadSession(EnergyModel)

    ready = session.start(_parsed_hello())
    speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
    silence = bytes(PCM_FRAME_BYTES * 20)
    messages = session.push(speech + silence) + session.finish()

    ready_payload = ready.as_dict()
    assert ready_payload["type"] == "ready"
    assert ready_payload["vad"] == {
        "sample_rate": 16_000,
        "channels": 1,
        "frame_samples": 512,
        "frame_ms": 32,
    }
    vad_messages = [
        output.message.as_dict()
        for output in messages
        if isinstance(output, (SpeechStartAction, SpeechEndAction))
        and output.message is not None
    ]
    assert [message["event"] for message in vad_messages] == [
        "speech_start",
        "speech_end",
    ]
    assert messages[-1].as_dict() == {
        "type": "stopped",
        "processed_frames": 26,
        "audio_duration_ms": 832,
        "peak_probability": 0.9,
    }


def test_browser_session_emits_ordered_speech_actions_without_owning_asr() -> None:
    session = BrowserVadSession(EnergyModel, asr_enabled=True)
    ready = session.start(_parsed_hello())
    speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
    silence = bytes(PCM_FRAME_BYTES * 20)

    outputs = session.push(speech + silence)

    assert ready.as_dict()["asr"] == {"enabled": True}
    assert isinstance(outputs[0], SpeechStartAction)
    assert outputs[0].pre_roll[0].sequence == 0
    assert any(isinstance(output, SpeechFrameAction) for output in outputs)
    assert isinstance(next(output for output in outputs if isinstance(output, SpeechEndAction)), SpeechEndAction)
    assert not any(output.as_dict().get("type") == "transcript" for output in outputs if hasattr(output, "as_dict"))


def test_browser_session_speech_action_timestamps_are_monotonic() -> None:
    now = 1_000_000_000

    def clock() -> int:
        nonlocal now
        now += 1_000_000
        return now

    session = BrowserVadSession(EnergyModel, asr_enabled=True, clock=clock)
    session.start(_parsed_hello())
    speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
    messages = session.push(speech + bytes(PCM_FRAME_BYTES * 20))

    speech_start = next(item for item in messages if isinstance(item, SpeechStartAction))
    speech_end = next(item for item in messages if isinstance(item, SpeechEndAction))
    assert speech_start.observed_ns < speech_end.observed_ns


@pytest.mark.parametrize(
    ("message", "error"),
    [
        ({"type": "audio"}, "first message"),
        (_hello(sample_rate=1), "sample_rate"),
        (_hello(channels=3), "channels"),
        (_hello(sample_width=4), "PCM16"),
        (_hello(sample_rate=True), "integer"),
    ],
)
def test_browser_protocol_rejects_invalid_hello(message: dict[str, object], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        parse_hello_message(message)


def test_browser_session_rejects_protocol_misuse() -> None:
    session = BrowserVadSession(EnergyModel)
    with pytest.raises(ValueError, match="not initialized"):
        session.push(b"\x00\x00")
    session.start(_parsed_hello())
    with pytest.raises(ValueError, match="already initialized"):
        session.start(_parsed_hello())
    with pytest.raises(ValueError, match="exceeds"):
        session.push(bytes(256 * 1024 + 1))
    session.finish()
    assert session.finish() == []
    with pytest.raises(ValueError, match="ended"):
        session.push(b"\x00\x00")


def test_aiohttp_server_serves_assets_and_streams_websocket() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    async def scenario() -> None:
        from aiohttp import web

        app = create_browser_app(model_factory=EnergyModel)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        sockets = site._server.sockets
        port = sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as client:
                async with client.get(f"http://127.0.0.1:{port}/health") as response:
                    assert await response.json() == {
                        "status": "ok",
                        "version": "0.1.0.dev0",
                        "browser_protocol_version": 1,
                    }
                async with client.get(f"http://127.0.0.1:{port}/") as response:
                    assert response.status == 200
                    assert "开始对话" in await response.text()
                    assert "default-src 'self'" in response.headers["Content-Security-Policy"]
                async with client.get(f"http://127.0.0.1:{port}/assets/app.js") as response:
                    assert response.status == 200
                    assert "getUserMedia" in await response.text()
                async with client.get(f"http://127.0.0.1:{port}/assets/sample-question.wav") as response:
                    assert response.status == 200
                    assert response.content_type == "audio/wav"
                    assert (await response.read()).startswith(b"RIFF")

                websocket = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await websocket.send_str(json.dumps(_hello()))
                assert (await websocket.receive_json())["type"] == "ready"
                await websocket.send_bytes((10_000).to_bytes(2, "little", signed=True) * 512 * 5)
                responses = [await websocket.receive_json(), await websocket.receive_json()]
                assert {response["type"] for response in responses} == {"vad_event", "level"}
                await websocket.send_str(json.dumps({"type": "stop"}))
                while True:
                    response = await websocket.receive()
                    if response.type is aiohttp.WSMsgType.TEXT:
                        payload = json.loads(response.data)
                        if payload["type"] == "stopped":
                            break
                await websocket.close()

                invalid = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await invalid.send_bytes(b"\x00\x00")
                assert await invalid.receive_json() == {
                    "type": "error",
                    "protocol_version": 1,
                    "code": "invalid_audio_chunk",
                    "message": "audio stream is not initialized",
                }
                await invalid.close()

                incompatible = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await incompatible.send_str(json.dumps(_hello(protocol_version=2)))
                assert await incompatible.receive_json() == {
                    "type": "error",
                    "protocol_version": 1,
                    "code": "unsupported_protocol_version",
                    "message": "unsupported protocol version: 2",
                    "supported_versions": [1],
                }
                close_message = await incompatible.receive()
                assert close_message.type is aiohttp.WSMsgType.CLOSE
                assert close_message.data == 1003

                async with client.get(
                    f"http://127.0.0.1:{port}/ws/vad",
                    headers={"Origin": "https://evil.example"},
                ) as response:
                    assert response.status == 403
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_mock_browser_app_discloses_mode_and_runs_complete_pipeline() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    async def scenario() -> None:
        from aiohttp import web

        from open_voice_agent.demo import (
            DemoEnergyVad,
            DemoLlmProvider,
            DemoStreamingAsr,
            DemoTtsProvider,
        )

        app = create_browser_app(
            model_factory=DemoEnergyVad,
            asr_factory=DemoStreamingAsr,
            llm_provider=DemoLlmProvider(),
            tts_provider=DemoTtsProvider(),
            demo_mode=True,
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as client:
                async with client.get(f"http://127.0.0.1:{port}/health") as response:
                    assert (await response.json())["mode"] == "mock"
                async with client.get(f"http://127.0.0.1:{port}/") as response:
                    page = await response.text()
                    assert 'data-demo-mode="true"' in page
                    assert "不调用真实 Provider" in page

                websocket = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await websocket.send_str(json.dumps(_hello()))
                assert (await websocket.receive_json())["type"] == "ready"
                speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
                await websocket.send_bytes(speech + bytes(PCM_FRAME_BYTES * 20))
                seen: dict[str, dict[str, object]] = {}
                while not {"transcript", "assistant", "audio_frame", "playback_state"} <= seen.keys():
                    message = await asyncio.wait_for(websocket.receive_json(), timeout=2)
                    if message["type"] == "assistant" and not message["is_final"]:
                        continue
                    seen[message["type"]] = message
                audio = seen["audio_frame"]
                assert audio["duration_ms"] == 500
                assert len(base64.b64decode(str(audio["payload"]))) == 24_000
                assert seen["transcript"]["text"] == "你好，请介绍一下这个项目"
                await websocket.close()
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_browser_server_reports_streaming_asr_failure_before_closing() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class BrokenAsr:
        def accept(self, frame: PcmFrame) -> TranscriptUpdate | None:
            raise RuntimeError(f"decoder failed at frame {frame.sequence}")

        def finish(self) -> TranscriptUpdate | None:
            return None

        def reset(self) -> None:
            pass

    async def scenario() -> None:
        from aiohttp import web

        app = create_browser_app(model_factory=EnergyModel, asr_factory=BrokenAsr)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as client:
                websocket = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await websocket.send_str(json.dumps(_hello()))
                await websocket.receive_json()
                speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
                await websocket.send_bytes(speech)

                assert await websocket.receive_json() == {
                    "type": "error",
                    "stage": "asr",
                    "message": "decoder failed at frame 0",
                }
                close_message = await websocket.receive()
                assert close_message.type is aiohttp.WSMsgType.CLOSE
                assert close_message.data == 1011
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_browser_server_starts_llm_after_final_transcript() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class FastLlm:
        capabilities = FakeLLM.capabilities

        async def stream(self, transcript):
            yield f"收到：{transcript}"

    async def scenario() -> None:
        from aiohttp import web

        app = create_browser_app(
            model_factory=EnergyModel,
            asr_factory=RecordingAsr,
            llm_provider=FastLlm(),
            tts_provider=FakeTTS(duration_ms=120),
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as client:
                websocket = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await websocket.send_str(json.dumps(_hello()))
                ready = await websocket.receive_json()
                assert ready["llm"] == {"enabled": True}
                assert ready["tts"] == {"enabled": True}
                speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
                silence = bytes(PCM_FRAME_BYTES * 20)
                await websocket.send_bytes(speech + silence)
                messages = []
                audio_frame = None
                assistant_final = None
                while audio_frame is None or assistant_final is None:
                    payload = await websocket.receive_json()
                    messages.append(payload)
                    if payload.get("type") == "assistant" and payload.get("is_final"):
                        assistant_final = payload
                    if payload.get("type") == "audio_frame":
                        audio_frame = payload
                assert any(item.get("text") == "你好" for item in messages if item["type"] == "transcript")
                assert assistant_final["text"] == "收到：你好"
                assert audio_frame["encoding"] == "pcm_s16le"
                await websocket.send_str(
                    json.dumps(
                        {
                            "type": "playback_started",
                            "turn_id": audio_frame["turn_id"],
                            "frame_id": audio_frame["frame_id"],
                        }
                    )
                )
                await websocket.send_str(
                    json.dumps(
                        {
                            "type": "playback_ack",
                            "turn_id": audio_frame["turn_id"],
                            "frame_id": audio_frame["frame_id"],
                        }
                    )
                )
                saw_playback_start = False
                saw_playback_end = False
                while True:
                    payload = await websocket.receive_json()
                    if payload.get("type") == "latency":
                        saw_playback_start |= "playback_first_started" in payload["milestones_ms"]
                        saw_playback_end |= "playback_first_ended" in payload["milestones_ms"]
                    if payload.get("type") == "playback_state" and payload.get("played_frames") == 1:
                        assert payload["played_text"] == "收到：你好"
                        break
                assert saw_playback_start is True
                assert saw_playback_end is True
                await websocket.close()
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_browser_disconnect_cancels_slow_generation() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class SlowLlm:
        capabilities = FakeLLM.capabilities

        def __init__(self):
            self.started = asyncio.Event()
            self.cancelled = asyncio.Event()

        async def stream(self, transcript):
            self.started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
            yield transcript

    async def scenario() -> None:
        from aiohttp import web

        llm = SlowLlm()
        app = create_browser_app(model_factory=EnergyModel, asr_factory=RecordingAsr, llm_provider=llm)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as client:
                websocket = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await websocket.send_str(json.dumps(_hello()))
                await websocket.receive_json()
                speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
                await websocket.send_bytes(speech + bytes(PCM_FRAME_BYTES * 20))
                await asyncio.wait_for(llm.started.wait(), timeout=2)
                await websocket.close()
                await asyncio.wait_for(llm.cancelled.wait(), timeout=2)
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_browser_connections_borrow_application_owned_providers() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class LifecycleLlm:
        capabilities = ProviderCapabilities(
            stage=ProviderStage.LLM,
            streaming_input=False,
            streaming_output=True,
            cancellation=CancellationMode.COOPERATIVE,
            warmup=True,
            async_close=True,
        )

        def __init__(self) -> None:
            self.events: list[str] = []

        async def warmup(self) -> None:
            self.events.append("warmup")

        async def aclose(self) -> None:
            self.events.append("close")

        async def stream(self, transcript: str):
            yield transcript

    async def scenario() -> None:
        from aiohttp import web

        provider = LifecycleLlm()
        app = create_browser_app(
            model_factory=EnergyModel,
            llm_provider=provider,
            own_providers=True,
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]

        async with aiohttp.ClientSession() as client:
            websocket = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
            await websocket.send_str(json.dumps(_hello()))
            await websocket.receive_json()
            await websocket.close()

        assert provider.events == ["warmup"]
        await runner.cleanup()
        assert provider.events == ["warmup", "close"]

    asyncio.run(scenario())


def test_browser_disconnect_during_tts_cancels_audio_generation() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class FastLlm:
        capabilities = FakeLLM.capabilities

        async def stream(self, transcript):
            yield f"收到：{transcript}。"

    class HangingTts:
        capabilities = FakeTTS.capabilities

        def __init__(self):
            self.waiting = asyncio.Event()
            self.cancelled = asyncio.Event()

        async def synthesize(self, text, *, round_id):
            async for frame in FakeTTS(duration_ms=120).synthesize(text, round_id=round_id):
                yield frame
            self.waiting.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise

    async def scenario() -> None:
        from aiohttp import web

        tts = HangingTts()
        app = create_browser_app(
            model_factory=EnergyModel,
            asr_factory=RecordingAsr,
            llm_provider=FastLlm(),
            tts_provider=tts,
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as client:
                websocket = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await websocket.send_str(json.dumps(_hello()))
                await websocket.receive_json()
                speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
                await websocket.send_bytes(speech + bytes(PCM_FRAME_BYTES * 20))
                while True:
                    if (await websocket.receive_json()).get("type") == "audio_frame":
                        break
                await asyncio.wait_for(tts.waiting.wait(), timeout=2)
                await websocket.close()
                await asyncio.wait_for(tts.cancelled.wait(), timeout=2)
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_browser_speech_start_cancels_active_llm_turn() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class SlowLlm:
        capabilities = FakeLLM.capabilities

        def __init__(self):
            self.cancelled = 0

        async def stream(self, transcript):
            try:
                yield f"开始回答：{transcript}"
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise

    async def scenario() -> None:
        from aiohttp import web

        llm = SlowLlm()
        app = create_browser_app(
            model_factory=EnergyModel,
            asr_factory=RecordingAsr,
            llm_provider=llm,
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as client:
                websocket = await client.ws_connect(f"http://127.0.0.1:{port}/ws/vad")
                await websocket.send_str(json.dumps(_hello()))
                await websocket.receive_json()
                speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
                silence = bytes(PCM_FRAME_BYTES * 20)
                await websocket.send_bytes(speech + silence)
                first_turn_id = None
                while first_turn_id is None:
                    payload = await websocket.receive_json()
                    if payload.get("type") == "assistant" and payload.get("delta"):
                        first_turn_id = payload["turn_id"]

                await websocket.send_bytes(speech)
                messages = []
                while not {
                    "assistant_cancelled",
                    "vad_event",
                }.issubset({item.get("type") for item in messages}):
                    messages.append(await websocket.receive_json())
                cancelled = next(item for item in messages if item.get("type") == "assistant_cancelled")
                assert cancelled == {
                    "type": "assistant_cancelled",
                    "turn_id": first_turn_id,
                    "reason": "user_speech",
                }
                assert next(
                    index
                    for index, item in enumerate(messages)
                    if item.get("type") == "assistant_cancelled"
                ) < next(
                    index
                    for index, item in enumerate(messages)
                    if item.get("type") == "vad_event"
                )
                assert llm.cancelled == 1
                await websocket.close()
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_browser_rejects_tts_without_llm() -> None:
    with pytest.raises(ValueError, match="requires an LLM"):
        create_browser_app(model_factory=EnergyModel, tts_provider=FakeTTS())


def test_browser_server_runner_passes_disabled_providers(monkeypatch) -> None:
    from aiohttp import web

    app = object()
    calls = []
    monkeypatch.setattr(browser_module, "create_browser_app", lambda *args, **kwargs: app)
    monkeypatch.setattr(web, "run_app", lambda value, **kwargs: calls.append((value, kwargs)))

    browser_module.run_browser_server("127.0.0.1", 9000)

    assert calls == [(app, {"host": "127.0.0.1", "port": 9000, "print": None})]


def test_browser_server_rejects_tts_without_llm(monkeypatch) -> None:
    with pytest.raises(ValueError, match="requires --llm"):
        browser_module.run_browser_server("127.0.0.1", 9000, enable_tts=True)
