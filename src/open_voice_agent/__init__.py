"""Open Voice Agent v2 — Minimal Streaming Voice Pipeline."""

from .config import VoiceConfig
from .server import create_app
from .session import VoiceSession

__version__ = "2.0.0"
__all__ = ["VoiceConfig", "VoiceSession", "create_app", "__version__"]
