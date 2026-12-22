#!/usr/bin/env python3
"""Live deployment smoke test: /health, /api/personas, and WS hello/ready/stop."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import urllib.request


def check_http(base_url: str) -> None:
    with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
        health = json.loads(resp.read().decode("utf-8"))
        assert health.get("status") == "ok", f"unexpected /health: {health}"
    with urllib.request.urlopen(f"{base_url}/api/personas", timeout=5) as resp:
        personas = json.loads(resp.read().decode("utf-8"))
        assert len(personas.get("personas", [])) >= 8, f"expected >=8 personas: {personas}"


async def check_ws(base_url: str) -> None:
    import aiohttp

    ws_url = base_url.replace("https://", "wss://").replace("http://", "ws://") + "/ws/vad"
    async with aiohttp.ClientSession() as client:
        async with client.ws_connect(ws_url, timeout=5) as ws:
            await ws.send_json(
                {
                    "type": "hello",
                    "protocol_version": 1,
                    "sample_rate": 16000,
                    "channels": 1,
                    "sample_width": 2,
                }
            )
            ready = await ws.receive_json()
            assert ready.get("type") == "ready", f"expected ready, got {ready}"
            await ws.send_json({"type": "stop"})
            stopped = await ws.receive_json()
            assert stopped.get("type") == "stopped", f"expected stopped, got {stopped}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a running Open Voice Agent browser server.")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    args = parser.parse_args()
    base_url = args.url.rstrip("/")
    check_http(base_url)
    asyncio.run(check_ws(base_url))
    print(f"Deploy smoke test passed for {base_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
