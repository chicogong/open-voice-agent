"""Unit tests for browser static asset caching, ETag 304 negotiation, and JS guardrails."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from importlib.resources import files

import pytest
from aiohttp.test_utils import TestClient, TestServer

from open_voice_agent.transport.browser import create_browser_app
from open_voice_agent.transport.browser_security import (
    ALLOWED_BROWSER_ASSETS,
    BINARY_BROWSER_ASSETS,
    asset_headers,
    browser_asset,
    browser_asset_bytes,
    browser_asset_etag,
)
from open_voice_agent.vad.model import VadProbabilityModel


class _StubVadModel(VadProbabilityModel):
    def reset(self) -> None:
        return None

    def probability(self, samples: object) -> float:
        return 0.0


def test_allowed_browser_assets_manifest_complete() -> None:
    assert BINARY_BROWSER_ASSETS.issubset(ALLOWED_BROWSER_ASSETS)
    for name in ALLOWED_BROWSER_ASSETS:
        raw = browser_asset_bytes(name)
        assert len(raw) > 0, f"Asset {name} should not be empty"
        etag = browser_asset_etag(name)
        assert etag.startswith('"') and etag.endswith('"')
        assert browser_asset_etag(name) == etag
        headers = asset_headers(name)
        assert headers["Cache-Control"] == "no-cache"
        assert headers["ETag"] == etag
        assert "Content-Security-Policy" in headers


def test_browser_asset_lru_cache_returns_cached_objects() -> None:
    first_css = browser_asset("styles.css")
    second_css = browser_asset("styles.css")
    assert first_css is second_css

    first_img = browser_asset_bytes("companion-idle.webp")
    second_img = browser_asset_bytes("companion-idle.webp")
    assert first_img is second_img
    assert first_img[:4] == b"RIFF"


def test_browser_asset_http_etag_and_304_not_modified() -> None:
    async def _run() -> None:
        app = create_browser_app(model_factory=_StubVadModel)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/assets/styles.css")
            assert resp.status == 200
            etag = resp.headers["ETag"]
            assert etag == browser_asset_etag("styles.css")
            assert resp.headers["Cache-Control"] == "no-cache"
            assert len(await resp.text()) > 1000

            cached = await client.get("/assets/styles.css", headers={"If-None-Match": etag})
            assert cached.status == 304
            assert await cached.read() == b""

            img = await client.get("/assets/companion-idle.webp")
            assert img.status == 200
            img_etag = img.headers["ETag"]
            img_cached = await client.get("/assets/companion-idle.webp", headers={"If-None-Match": img_etag})
            assert img_cached.status == 304

            missing = await client.get("/assets/does-not-exist.js")
            assert missing.status == 404

    asyncio.run(_run())


def test_browser_javascript_syntax_guardrail() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    browser_dir = files("open_voice_agent.browser")
    for name in ALLOWED_BROWSER_ASSETS:
        if not name.endswith(".js"):
            continue
        js_path = str(browser_dir.joinpath(name))
        result = subprocess.run([node, "--check", js_path], capture_output=True, text=True, check=False)
        assert result.returncode == 0, f"JS syntax check failed for {name}: {result.stderr}"


def test_browser_javascript_no_inner_html() -> None:
    for name in ALLOWED_BROWSER_ASSETS:
        if not name.endswith(".js"):
            continue
        source = browser_asset(name)
        for lineno, line in enumerate(source.splitlines(), start=1):
            assert "innerHTML" not in line, (
                f"Disallowed innerHTML in {name}:{lineno}: {line.strip()}"
            )


def test_browser_app_js_uses_audio_capture_context_accessors() -> None:
    import re

    app_source = browser_asset("app.js")
    capture_source = browser_asset("audio-capture.js")
    assert re.search(r"\bcontext\b", app_source) is None, "app.js must not reference undeclared bare 'context'"
    assert "getContext:" in capture_source
    assert "ensureContext:" in capture_source
