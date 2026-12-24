"""Security headers, origin checks, and static asset helpers for browser transport."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from importlib.resources import files
from urllib.parse import urlsplit

ALLOWED_BROWSER_ASSETS: dict[str, str] = {
    "app.js": "application/javascript",
    "server-handlers.js": "application/javascript",
    "stage-engine.js": "application/javascript",
    "vision-client.js": "application/javascript",
    "audio-capture.js": "application/javascript",
    "audio-player.js": "application/javascript",
    "audio-worklet.js": "application/javascript",
    "styles.css": "text/css",
    "favicon.svg": "image/svg+xml",
    "sample-question.wav": "audio/wav",
    "companion-idle.webp": "image/webp",
    "companion-talk.webp": "image/webp",
    "companion-blink.webp": "image/webp",
}

BINARY_BROWSER_ASSETS: frozenset[str] = frozenset({
    "sample-question.wav",
    "companion-idle.webp",
    "companion-talk.webp",
    "companion-blink.webp",
})


@lru_cache(maxsize=32)
def browser_asset(name: str) -> str:
    return files("open_voice_agent.browser").joinpath(name).read_text(encoding="utf-8")


@lru_cache(maxsize=32)
def browser_asset_bytes(name: str) -> bytes:
    return files("open_voice_agent.browser").joinpath(name).read_bytes()


@lru_cache(maxsize=32)
def browser_asset_etag(name: str) -> str:
    digest = hashlib.sha256(browser_asset_bytes(name)).hexdigest()[:16]
    return f'"{digest}"'


def security_headers() -> dict[str, str]:
    return {
        "Content-Security-Policy": (
            "default-src 'self'; connect-src 'self' ws: wss:; media-src 'self' blob:; style-src 'self'"
        ),
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
    }


def asset_headers(name: str) -> dict[str, str]:
    return {
        **security_headers(),
        "Cache-Control": "no-cache",
        "ETag": browser_asset_etag(name),
    }


def is_valid_ws_origin(origin: str | None, host: str) -> bool:
    if origin is None:
        return True
    return urlsplit(origin).netloc.lower() == host.lower()
