"""Open Voice Agent v2 — Minimal Streaming Voice Pipeline."""

from .config import VoiceConfig
from .server import apply_profile, create_app
from .session import VoiceSession

__version__ = "2.0.0"
__all__ = ["VoiceConfig", "VoiceSession", "__version__", "apply_profile", "create_app"]
