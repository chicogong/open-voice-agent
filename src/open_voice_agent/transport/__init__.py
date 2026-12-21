"""Transport adapters for real-time audio streams."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from open_voice_agent.transport.config import BrowserServerConfig

if TYPE_CHECKING:
    from open_voice_agent.transport.browser import (
        BrowserVadSession,
        create_browser_app,
        run_browser_server,
    )

__all__ = [
    "BrowserServerConfig",
    "BrowserVadSession",
    "create_browser_app",
    "run_browser_server",
]


def __getattr__(name: str) -> Any:
    if name in {"BrowserVadSession", "create_browser_app", "run_browser_server"}:
        from open_voice_agent.transport import browser

        return getattr(browser, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
