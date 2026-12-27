"""Single-source configuration for Open Voice Agent v2."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SYSTEM_PROMPT = (
    "你是一个自然、聪明、直截了当的实时语音助手。"
    "用口语化、清晰准确的方式回答，每次回复尽量控制在两到三句话内，直击重点。"
    "不要使用 Markdown 符号、列表编号、星号或表情符号，因为你的回答会直接合成为语音播报。"
    "遇到技术或专业问题时，务必保证逻辑和因果关系准确，宁可简短精准，不要胡乱编造。"
)


def _default_vad_model() -> str:
    candidates = [
        Path.cwd() / ".models" / "silero_vad.onnx",
        Path(__file__).resolve().parents[2] / ".models" / "silero_vad.onnx",
        Path.home() / ".cache" / "open-voice-agent" / "silero_vad.onnx",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return ""


def _build_url(scheme: str, host: str, port: int, path: str) -> str:
    return f"{scheme}://{host}:{port}{path}"


@dataclass(slots=True)
class VoiceConfig:
    """All runtime settings for the streaming VAD -> ASR -> LLM -> TTS pipeline."""

    # Local server
    host: str = "127.0.0.1"
    port: int = 8766

    # Upstream endpoints (defaults target L40 + L20 local tunnels)
    asr_url: str = ""
    llm_base_url: str = ""
    llm_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    llm_api_key: str = "local"
    tts_url: str = ""
    tts_sample_rate: int = 24_000
    tts_voice: str = ""

    # VAD & turn-taking
    vad_model_path: str = ""
    input_sample_rate: int = 16_000
    vad_threshold: float = 0.5
    silence_ms: int = 320
    min_speech_ms: int = 160
    pre_roll_ms: int = 256
    barge_in_frames: int = 3

    # Conversation
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_history_turns: int = 16
    asr_finish_timeout_s: float = 2.0
    llm_temperature: float = 0.4
    llm_max_tokens: int = 220

    def __post_init__(self) -> None:
        if not self.asr_url:
            self.asr_url = _build_url("ws", "127.0.0.1", 18302, "/ws/asr")
        if not self.llm_base_url:
            self.llm_base_url = _build_url("http", "127.0.0.1", 18301, "/v1")
        if not self.tts_url:
            self.tts_url = _build_url("ws", "127.0.0.1", 18202, "/v1/audio/stream")
        if not self.vad_model_path:
            self.vad_model_path = _default_vad_model()

    @classmethod
    def from_env(cls) -> VoiceConfig:
        """Load overrides from OVA_* environment variables."""
        return cls(
            host=os.getenv("OVA_HOST") or "127.0.0.1",
            port=int(os.getenv("OVA_PORT") or "8766"),
            asr_url=os.getenv("OVA_ASR_URL") or "",
            llm_base_url=os.getenv("OVA_LLM_BASE_URL") or "",
            llm_model=os.getenv("OVA_LLM_MODEL") or "Qwen/Qwen3-4B-Instruct-2507",
            llm_api_key=os.getenv("OVA_LLM_API_KEY") or "local",
            tts_url=os.getenv("OVA_TTS_URL") or "",
            tts_sample_rate=int(os.getenv("OVA_TTS_SAMPLE_RATE") or "24000"),
            tts_voice=os.getenv("OVA_TTS_VOICE") or "",
            vad_model_path=os.getenv("OVA_VAD_MODEL") or "",
            silence_ms=int(os.getenv("OVA_SILENCE_MS") or "320"),
        )
