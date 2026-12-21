"""Typed configuration for the local browser voice server."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class BrowserServerConfig:
    """Declarative runtime configuration for ``run_browser_server``."""

    host: str = "127.0.0.1"
    port: int = 8765
    model_path: Path | None = None
    asr_model_dir: Path | None = None
    enable_asr: bool = False
    enable_llm: bool = False
    llm_provider: str = "ollama"
    ollama_url: str = "http://127.0.0.1:11434"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "qwen3:4b-instruct"
    enable_tts: bool = False
    tts_model_dir: Path | None = None
    tts_speaker: int = 30
    tts_speed: float = 1.0
    smart_turn: bool = True
    demo_mode: bool = False

    def __post_init__(self) -> None:
        if self.port <= 0 or self.port > 65535:
            raise ValueError("port must be between 1 and 65535")
        if self.llm_provider not in {"ollama", "openai"}:
            raise ValueError(f"unsupported llm_provider: {self.llm_provider}")
        if self.tts_speed <= 0:
            raise ValueError("tts_speed must be positive")
        if self.enable_tts and not self.enable_llm:
            raise ValueError("--tts requires --llm")
        if self.demo_mode and any(
            (
                self.model_path is not None,
                self.enable_asr,
                self.asr_model_dir is not None,
                self.enable_llm,
                self.enable_tts,
                self.tts_model_dir is not None,
            )
        ):
            raise ValueError("demo_mode cannot be combined with model or provider options")
