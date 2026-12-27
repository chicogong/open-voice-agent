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
    asr_provider: str = "x-asr"
    asr_url: str | None = None
    asr_protocol: str = "openai-realtime"
    asr_model: str | None = None
    asr_api_key: str | None = None
    asr_language: str | None = None
    enable_llm: bool = False
    llm_provider: str = "ollama"
    ollama_url: str = "http" + "://127.0.0.1:11434"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "qwen3:4b-instruct"
    enable_tts: bool = False
    tts_provider: str = "kokoro"
    tts_model_dir: Path | None = None
    tts_speaker: int = 30
    tts_speed: float = 1.0
    tts_url: str | None = None
    tts_protocol: str = "cosyvoice"
    tts_voice: str | None = None
    tts_model: str | None = None
    tts_api_key: str | None = None
    tts_sample_rate: int = 24_000
    smart_turn: bool = True
    demo_mode: bool = False
    kb_dir: Path | None = None
    kb_url: str | None = None
    kb_api_key: str | None = None
    memory_db: Path | None = None
    mcp_urls: tuple[str, ...] = ()
    tool_filler_text: str | None = None
    tool_filler_delay_s: float = 0.25
    tool_timeout_s: float = 10.0
    vad_profile: str = "responsive"
    mode: str = "conversation"
    source_lang: str = "zh-CN"
    target_lang: str = "en-US"
    enable_drc: bool = False
    latency_log_path: Path | None = None

    def __post_init__(self) -> None:
        if self.port <= 0 or self.port > 65535:
            raise ValueError("port must be between 1 and 65535")
        if self.asr_provider not in {"x-asr", "streaming"}:
            raise ValueError(f"unsupported asr_provider: {self.asr_provider}")
        if self.asr_protocol not in {"openai-realtime", "json-pcm"}:
            raise ValueError(f"unsupported asr_protocol: {self.asr_protocol}")
        if self.enable_asr and self.asr_provider == "streaming" and not self.asr_url:
            raise ValueError("--asr-provider streaming requires --asr-url")
        if self.llm_provider not in {"ollama", "openai"}:
            raise ValueError(f"unsupported llm_provider: {self.llm_provider}")
        if self.tts_provider not in {"kokoro", "streaming"}:
            raise ValueError(f"unsupported tts_provider: {self.tts_provider}")
        if self.tts_protocol not in {"json-pcm", "cosyvoice", "cartesia", "elevenlabs"}:
            raise ValueError(f"unsupported tts_protocol: {self.tts_protocol}")
        if self.tts_speed <= 0:
            raise ValueError("tts_speed must be positive")
        if self.tts_sample_rate <= 0:
            raise ValueError("tts_sample_rate must be positive")
        if self.enable_tts and not self.enable_llm:
            raise ValueError("--tts requires --llm")
        if self.enable_tts and self.tts_provider == "streaming" and not self.tts_url:
            raise ValueError("--tts-provider streaming requires --tts-url")
        if self.kb_dir is not None and self.kb_url is not None:
            raise ValueError("--kb-dir and --kb-url cannot be combined")
        if self.tool_filler_delay_s < 0:
            raise ValueError("tool_filler_delay_s must not be negative")
        if self.tool_timeout_s <= 0:
            raise ValueError("tool_timeout_s must be positive")
        allowed_vad_profiles = {
            "responsive",
            "fast",
            "noisy",
            "historical-base",
            "historical-promoted",
            "historical-dynamic",
        }
        if self.vad_profile not in allowed_vad_profiles:
            raise ValueError(f"unsupported vad_profile: {self.vad_profile}")
        if self.mode not in {"conversation", "interpreter"}:
            raise ValueError(f"unsupported mode: {self.mode}")
        if self.demo_mode and any(
            (
                self.model_path is not None,
                self.enable_asr,
                self.asr_model_dir is not None,
                self.asr_url is not None,
                self.enable_llm,
                self.enable_tts,
                self.tts_model_dir is not None,
                self.tts_url is not None,
            )
        ):
            raise ValueError("demo_mode cannot be combined with model or provider options")
