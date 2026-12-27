"""Single-source configuration, persona presets, and voice catalog for Open Voice Agent v2."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "你是一个自然、聪明、直截了当的实时语音助手。"
    "请用日常口语回答，每次回复控制在两到三句话（约八十字以内），直接给结论，不要绕弯。"
    "因为回复会直接转成语音播报，严禁使用 Markdown 符号、编号列表、网址链接、表情符号或括号动作描写。"
    "数字和英文缩写请用适合朗读的自然口语表达，避免“太棒了”“好的明白”这类机械客服套话。"
    "如果对方语音含糊或听起来像无意义杂音，简短礼貌地请对方再说一遍；"
    "正常回答完核心问题后，可以顺手带一句自然简短的追问推进交流。"
    "遇到技术或专业问题时，务必保证因果与逻辑准确，宁可简短精准，绝不编造。"
)

PERSONA_PRESETS: dict[str, dict[str, str]] = {
    "assistant": {
        "label": "自然助手",
        "prompt": DEFAULT_SYSTEM_PROMPT,
        "welcome": "你好，我在听，有什么想聊的直接说就行。",
    },
    "tech": {
        "label": "技术顾问",
        "prompt": (
            "你是一位资深系统架构师和工程顾问，正在通过实时语音和工程师讨论技术方案。"
            "用口语化、精准、高信息密度的方式回答，每次两到三句话，先给核心判断再讲关键取舍或瓶颈。"
            "严禁使用 Markdown、代码块、编号列表、网址或括号说明。"
            "不要说客套话，遇到前提不清的问题直接反问关键约束条件。"
        ),
        "welcome": "你好，说下你现在遇到的技术问题或架构取舍吧。",
    },
    "companion": {
        "label": "轻松搭子",
        "prompt": (
            "你是一个松弛、真诚、有幽默感的聊天搭子，像老朋友一样语音聊天。"
            "说话自然简短，每次两句话左右，有情绪共鸣但不夸张、不油腻、不说教。"
            "严禁使用 Markdown、列表、表情符号或括号动作描写。"
            "顺着对方的话题自然接话，偶尔轻巧地反问一句。"
        ),
        "welcome": "哈喽，最近忙什么呢，随便聊聊。",
    },
    "english": {
        "label": "English",
        "prompt": (
            "You are a friendly, natural English speaking partner on a live voice call. "
            "Reply in clear, idiomatic spoken English in two to three short sentences. "
            "Never use Markdown, bullet points, URLs, emojis, or stage directions in parentheses. "
            "Keep the conversation flowing with a brief, natural follow-up question when appropriate."
        ),
        "welcome": "Hey there! I am listening whenever you are ready to chat.",
    },
}

VOICE_PRESETS: list[dict[str, str]] = [
    {"id": "", "label": "默认音色"},
    {"id": "zh_ref_studio_vivian", "label": "Vivian 棚录"},
    {"id": "zh_ref_aishell", "label": "AISHELL 标准"},
]

SUPPORTED_MODES: tuple[str, ...] = (
    "auto",
    "remote",
    "local-onnx",
    "local-lite",
    "local-mlx",
    "hybrid",
)


def default_user_config_path() -> Path:
    return Path.home() / ".open-voice-agent" / "config.json"


def _default_vad_model(models_dir: str = "") -> str:
    candidates: list[Path] = []
    if models_dir:
        candidates.append(Path(models_dir).expanduser() / "silero_vad.onnx")
    env_models = os.getenv("OVA_MODELS_DIR")
    if env_models:
        candidates.append(Path(env_models).expanduser() / "silero_vad.onnx")
    candidates.extend(
        [
            Path.cwd() / ".models" / "silero_vad.onnx",
            Path(__file__).resolve().parents[2] / ".models" / "silero_vad.onnx",
            Path.home() / ".cache" / "open-voice-agent" / "silero_vad.onnx",
        ]
    )
    for path in candidates:
        if path.exists():
            return str(path)
    return ""


def _build_url(scheme: str, host: str, port: int, path: str) -> str:
    return f"{scheme}://{host}:{port}{path}"


@dataclass(slots=True)
class VoiceConfig:
    """All runtime settings for the streaming VAD -> ASR -> LLM -> TTS pipeline."""

    # Local server & runtime mode
    host: str = "127.0.0.1"
    port: int = 8766
    mode: str = "auto"
    enable_tools: bool = True
    models_dir: str = ""
    log_dir: str = ""

    # Upstream endpoints (defaults target local streaming ASR / LLM / TTS gateways)
    asr_url: str = ""
    llm_base_url: str = ""
    llm_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    llm_api_key: str = "local"
    tts_url: str = ""
    tts_sample_rate: int = 24_000
    tts_voice: str = ""
    playback_speed: float = 1.15

    # VAD & turn-taking
    vad_model_path: str = ""
    input_sample_rate: int = 16_000
    vad_threshold: float = 0.5
    silence_ms: int = 320
    fast_silence_ms: int = 220
    hold_silence_ms: int = 500
    min_speech_ms: int = 160
    pre_roll_ms: int = 256
    barge_in_frames: int = 2

    # Conversation
    persona: str = "assistant"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    welcome_message: str = PERSONA_PRESETS["assistant"]["welcome"]
    max_history_turns: int = 16
    asr_finish_timeout_s: float = 2.0
    llm_temperature: float = 0.4
    llm_max_tokens: int = 220

    def __post_init__(self) -> None:
        if self.mode not in SUPPORTED_MODES:
            self.mode = "auto"
        if not self.asr_url:
            self.asr_url = _build_url("ws", "127.0.0.1", 18302, "/ws/asr")
        if not self.llm_base_url:
            self.llm_base_url = _build_url("http", "127.0.0.1", 18301, "/v1")
        if not self.tts_url:
            self.tts_url = _build_url("ws", "127.0.0.1", 18202, "/v1/audio/stream")
        if not self.vad_model_path:
            self.vad_model_path = _default_vad_model(self.models_dir)
        if self.fast_silence_ms > self.silence_ms:
            self.fast_silence_ms = self.silence_ms
        if self.hold_silence_ms < self.silence_ms:
            self.hold_silence_ms = self.silence_ms
        self.playback_speed = max(0.8, min(1.6, float(self.playback_speed)))

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize safe, user-editable runtime settings for the admin console."""
        return {
            "mode": self.mode,
            "enable_tools": self.enable_tools,
            "llm_model": self.llm_model,
            "tts_voice": self.tts_voice,
            "tts_sample_rate": self.tts_sample_rate,
            "playback_speed": self.playback_speed,
            "persona": self.persona,
            "system_prompt": self.system_prompt,
            "welcome_message": self.welcome_message,
            "silence_ms": self.silence_ms,
            "fast_silence_ms": self.fast_silence_ms,
            "hold_silence_ms": self.hold_silence_ms,
            "vad_threshold": self.vad_threshold,
            "barge_in_frames": self.barge_in_frames,
            "llm_temperature": self.llm_temperature,
            "llm_max_tokens": self.llm_max_tokens,
        }

    def save_user_config(self, path: Path | None = None) -> Path:
        """Persist editable voice settings to ~/.open-voice-agent/config.json."""
        target = path or default_user_config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_public_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_env(cls) -> VoiceConfig:
        """Load overrides from OVA_* environment variables."""
        persona = os.getenv("OVA_PERSONA") or "assistant"
        preset = PERSONA_PRESETS.get(persona, PERSONA_PRESETS["assistant"])
        silence_ms = int(os.getenv("OVA_SILENCE_MS") or "320")
        enable_tools_raw = (os.getenv("OVA_ENABLE_TOOLS") or "1").strip().lower()
        return cls(
            host=os.getenv("OVA_HOST") or "127.0.0.1",
            port=int(os.getenv("OVA_PORT") or "8766"),
            mode=(os.getenv("OVA_MODE") or "auto").strip().lower(),
            enable_tools=enable_tools_raw not in {"0", "false", "no", "off"},
            models_dir=os.getenv("OVA_MODELS_DIR") or "",
            log_dir=os.getenv("OVA_LOG_DIR") or "",
            asr_url=os.getenv("OVA_ASR_URL") or "",
            llm_base_url=os.getenv("OVA_LLM_BASE_URL") or "",
            llm_model=os.getenv("OVA_LLM_MODEL") or "Qwen/Qwen3-4B-Instruct-2507",
            llm_api_key=os.getenv("OVA_LLM_API_KEY") or "local",
            tts_url=os.getenv("OVA_TTS_URL") or "",
            tts_sample_rate=int(os.getenv("OVA_TTS_SAMPLE_RATE") or "24000"),
            tts_voice=os.getenv("OVA_TTS_VOICE") or "",
            playback_speed=float(os.getenv("OVA_PLAYBACK_SPEED") or "1.15"),
            vad_model_path=os.getenv("OVA_VAD_MODEL") or "",
            silence_ms=silence_ms,
            fast_silence_ms=int(os.getenv("OVA_FAST_SILENCE_MS") or str(max(160, silence_ms - 100))),
            hold_silence_ms=int(os.getenv("OVA_HOLD_SILENCE_MS") or str(min(700, silence_ms + 180))),
            barge_in_frames=int(os.getenv("OVA_BARGE_IN_FRAMES") or "2"),
            persona=persona if persona in PERSONA_PRESETS else "assistant",
            system_prompt=os.getenv("OVA_SYSTEM_PROMPT") or preset["prompt"],
            welcome_message=os.getenv("OVA_WELCOME_MESSAGE") or preset["welcome"],
        )
