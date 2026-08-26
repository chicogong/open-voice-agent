import asyncio
import json

import pytest

from open_voice_agent.llm.ollama import OllamaStreamingLlm
from open_voice_agent.runtime.providers import ConversationTurn


def test_ollama_streams_content_and_records_metrics() -> None:
    pytest.importorskip("aiohttp")

    async def scenario() -> None:
        from aiohttp import web

        received = {}

        async def chat(request):
            received.update(await request.json())
            response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
            await response.prepare(request)
            for payload in (
                {"message": {"role": "assistant", "content": "你"}, "done": False},
                {
                    "message": {"role": "assistant", "content": "好"},
                    "done": True,
                    "prompt_eval_count": 12,
                    "eval_count": 2,
                    "load_duration": 3_000_000,
                    "prompt_eval_duration": 4_000_000,
                    "eval_duration": 100_000_000,
                },
            ):
                await response.write(json.dumps(payload).encode() + b"\n")
            return response

        app = web.Application()
        app.router.add_post("/api/chat", chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            provider = OllamaStreamingLlm(base_url=f"http://127.0.0.1:{port}", model="test", max_tokens=9)
            chunks = [chunk async for chunk in provider.stream("  你好  ")]
            assert chunks == ["你", "好"]
            assert received["model"] == "test"
            assert received["stream"] is True
            assert received["messages"][-1]["content"] == "你好"
            assert received["options"]["num_predict"] == 9
            assert provider.last_metrics is not None
            assert provider.last_metrics.tokens_per_second == 20
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_ollama_sends_conversation_history_as_chat_roles() -> None:
    pytest.importorskip("aiohttp")

    async def scenario() -> None:
        from aiohttp import web

        received = {}

        async def chat(request):
            received.update(await request.json())
            return web.Response(
                body=b'{"message":{"content":"sea"},"done":true}\n',
                content_type="application/x-ndjson",
            )

        app = web.Application()
        app.router.add_post("/api/chat", chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            provider = OllamaStreamingLlm(base_url=f"http://127.0.0.1:{port}")
            chunks = [
                chunk
                async for chunk in provider.stream_conversation(
                    (ConversationTurn("暗号是海豚", "记住了"),),
                    "暗号是什么？",
                )
            ]
            assert chunks == ["sea"]
            assert received["messages"][1:] == [
                {"role": "user", "content": "暗号是海豚"},
                {"role": "assistant", "content": "记住了"},
                {"role": "user", "content": "暗号是什么？"},
            ]
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (500, b"model missing", "HTTP 500"),
        (200, b"not json\n", "malformed NDJSON"),
        (200, b'{"done":false}\n', "missing message"),
        (200, b'{"message":{"content":3}}\n', "must be text"),
    ],
)
def test_ollama_reports_protocol_failures(status: int, body: bytes, error: str) -> None:
    pytest.importorskip("aiohttp")

    async def scenario() -> None:
        from aiohttp import web

        async def chat(_):
            return web.Response(status=status, body=body)

        app = web.Application()
        app.router.add_post("/api/chat", chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            provider = OllamaStreamingLlm(base_url=f"http://127.0.0.1:{port}")
            with pytest.raises(RuntimeError, match=error):
                _ = [chunk async for chunk in provider.stream("hello")]
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_ollama_rejects_invalid_configuration_and_empty_input() -> None:
    with pytest.raises(ValueError, match="absolute"):
        OllamaStreamingLlm(base_url="localhost")
    with pytest.raises(ValueError, match="positive"):
        OllamaStreamingLlm(timeout_s=0)
    with pytest.raises(ValueError, match="positive"):
        OllamaStreamingLlm(max_tokens=0)

    async def empty() -> None:
        provider = OllamaStreamingLlm()
        with pytest.raises(ValueError, match="empty"):
            _ = [chunk async for chunk in provider.stream("  ")]

    asyncio.run(empty())


def test_ollama_warmup_loads_model_with_keep_alive() -> None:
    pytest.importorskip("aiohttp")

    async def scenario() -> None:
        from aiohttp import web

        received = {}

        async def chat(request):
            received.update(await request.json())
            return web.json_response({"message": {"content": ""}, "done": True})

        app = web.Application()
        app.router.add_post("/api/chat", chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        try:
            provider = OllamaStreamingLlm(base_url=f"http://127.0.0.1:{port}", model="warm")
            await provider.warmup()
            assert received["model"] == "warm"
            assert received["keep_alive"] == "10m"
            assert received["options"]["num_predict"] == 1
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
