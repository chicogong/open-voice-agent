import asyncio
import json

import pytest

from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.transport.browser import BrowserVadSession, create_browser_app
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
    message: dict[str, object] = {"type": "hello", "sample_rate": 16_000, "channels": 1, "sample_width": 2}
    message.update(changes)
    return message


def test_browser_session_emits_levels_and_endpoint_events() -> None:
    session = BrowserVadSession(EnergyModel)

    ready = session.start(_hello())
    speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
    silence = bytes(PCM_FRAME_BYTES * 20)
    messages = session.push(speech + silence) + session.finish()

    assert ready["type"] == "ready"
    assert ready["vad"] == {"sample_rate": 16_000, "channels": 1, "frame_samples": 512, "frame_ms": 32}
    assert [message["event"] for message in messages if message["type"] == "vad_event"] == [
        "speech_start",
        "speech_end",
    ]
    assert messages[-1] == {
        "type": "stopped",
        "processed_frames": 26,
        "audio_duration_ms": 832,
        "peak_probability": 0.9,
    }


def test_browser_session_feeds_vad_preroll_and_emits_partial_and_final_transcripts() -> None:
    streams: list[RecordingAsr] = []

    def asr_factory() -> RecordingAsr:
        stream = RecordingAsr()
        streams.append(stream)
        return stream

    session = BrowserVadSession(EnergyModel, asr_factory)
    ready = session.start(_hello())
    speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
    silence = bytes(PCM_FRAME_BYTES * 20)

    messages = session.push(speech + silence)

    assert ready["asr"] == {"enabled": True}
    transcripts = [message for message in messages if message["type"] == "transcript"]
    assert [message["text"] for message in transcripts] == ["你", "你好"]
    assert [message["is_final"] for message in transcripts] == [False, True]
    assert streams[0].sequences[0] == 0
    assert streams[0].sequences[-1] == 25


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
def test_browser_session_rejects_invalid_hello(message: dict[str, object], error: str) -> None:
    session = BrowserVadSession(EnergyModel)

    with pytest.raises(ValueError, match=error):
        session.start(message)


def test_browser_session_rejects_protocol_misuse() -> None:
    session = BrowserVadSession(EnergyModel)
    with pytest.raises(ValueError, match="not initialized"):
        session.push(b"\x00\x00")
    session.start(_hello())
    with pytest.raises(ValueError, match="already initialized"):
        session.start(_hello())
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
                    assert await response.json() == {"status": "ok", "version": "0.1.0.dev0"}
                async with client.get(f"http://127.0.0.1:{port}/") as response:
                    assert response.status == 200
                    assert "开始监听" in await response.text()
                    assert "default-src 'self'" in response.headers["Content-Security-Policy"]
                async with client.get(f"http://127.0.0.1:{port}/assets/app.js") as response:
                    assert response.status == 200
                    assert "getUserMedia" in await response.text()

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
                assert (await invalid.receive_json()) == {"type": "error", "message": "audio stream is not initialized"}
                await invalid.close()

                async with client.get(
                    f"http://127.0.0.1:{port}/ws/vad",
                    headers={"Origin": "https://evil.example"},
                ) as response:
                    assert response.status == 403
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_browser_server_starts_llm_after_final_transcript() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class FastLlm:
        async def stream(self, transcript):
            yield f"收到：{transcript}"

    async def scenario() -> None:
        from aiohttp import web

        app = create_browser_app(
            model_factory=EnergyModel,
            asr_factory=RecordingAsr,
            llm_provider=FastLlm(),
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
                speech = (10_000).to_bytes(2, "little", signed=True) * 512 * 6
                silence = bytes(PCM_FRAME_BYTES * 20)
                await websocket.send_bytes(speech + silence)
                messages = []
                while True:
                    payload = await websocket.receive_json()
                    messages.append(payload)
                    if payload.get("type") == "assistant" and payload.get("is_final"):
                        break
                assert any(item.get("text") == "你好" for item in messages if item["type"] == "transcript")
                assert messages[-1]["text"] == "收到：你好"
                await websocket.close()
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_browser_speech_start_cancels_active_llm_turn() -> None:
    aiohttp = pytest.importorskip("aiohttp")

    class SlowLlm:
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
                while not any(item.get("type") == "assistant_cancelled" for item in messages):
                    messages.append(await websocket.receive_json())
                cancelled = next(item for item in messages if item.get("type") == "assistant_cancelled")
                assert cancelled == {
                    "type": "assistant_cancelled",
                    "turn_id": first_turn_id,
                    "reason": "user_speech",
                }
                assert llm.cancelled == 1
                await websocket.close()
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
