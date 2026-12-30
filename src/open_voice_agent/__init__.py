"""Open Voice Agent v2 — Minimal Streaming Voice Pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .config import VoiceConfig

if TYPE_CHECKING:
    from .server import apply_profile, create_app
    from .session import VoiceSession

__version__ = "2.0.0"
__all__ = ["VoiceConfig", "VoiceSession", "__version__", "apply_profile", "create_app"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from .server import create_app

        return create_app
    if name == "apply_profile":
        from .server import apply_profile

        return apply_profile
    if name == "VoiceSession":
        from .session import VoiceSession

        return VoiceSession
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
