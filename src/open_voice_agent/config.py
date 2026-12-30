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
    "assistant": {"label": "自然助手", "prompt": DEFAULT_SYSTEM_PROMPT, "welcome": "你好，我在听，有什么想聊的直接说就行。"},
    "tech": {
        "label": "技术顾问",
        "prompt": "你是一位资深系统架构师和工程顾问，用口语化、精准、高信息密度的方式回答，每次两到三句话，先给结论再讲取舍或瓶颈。严禁 Markdown、列表、网址或括号说明。",
        "welcome": "你好，说下你现在遇到的技术问题或架构取舍吧。",
    },
    "companion": {
        "label": "轻松搭子",
        "prompt": "你是一个松弛、真诚、有幽默感的聊天搭子，像老朋友一样语音聊天，每次两句话左右，不油腻不说教。严禁 Markdown、列表、表情或括号动作。",
        "welcome": "哈喽，最近忙什么呢，随便聊聊。",
    },
    "english": {
        "label": "English",
        "prompt": "You are a friendly, natural English speaking partner on a live voice call. Reply in clear, idiomatic spoken English in 2-3 short sentences. Never use Markdown, bullets, URLs, emojis, or stage directions.",
        "welcome": "Hey there! I am listening whenever you are ready to chat.",
    },
}

VOICE_PRESETS: list[dict[str, str]] = [
    {"id": "", "label": "默认音色"},
    {"id": "zh_ref_studio_vivian", "label": "Vivian 棚录"},
    {"id": "zh_ref_aishell", "label": "AISHELL 标准"},
]

SUPPORTED_MODES: tuple[str, ...] = ("auto", "remote", "local-onnx", "local-lite", "local-mlx", "hybrid")
SUPPORTED_PROFILES: tuple[str, ...] = ("auto", "local", "local-mlx", "local-onnx", "local-lite", "remote")
DEFAULT_LOCAL_OLLAMA_MODEL = "qwen3:4b-instruct"


def default_user_config_path() -> Path:
    return Path.home() / ".open-voice-agent" / "config.json"


def resolve_vad_model(models_dir: str = "") -> str:
    roots = [
        *(Path(d).expanduser() for d in (models_dir, os.getenv("OVA_MODELS_DIR") or "") if d),
        Path.cwd() / ".models",
        Path(__file__).resolve().parents[2] / ".models",
        Path.home() / ".cache" / "open-voice-agent",
    ]
    for root in roots:
        cand = root / "silero_vad.onnx"
        if cand.exists():
            return str(cand)
    return ""


def _build_url(scheme: str, host: str, port: int, path: str) -> str:
    return f"{scheme}://{host}:{port}{path}"


@dataclass(slots=True)
class VoiceConfig:
    host: str = "127.0.0.1"
    port: int = 8766
    mode: str = "auto"
    profile: str = ""
    enable_tools: bool = True
    models_dir: str = ""
    log_dir: str = ""
    asr_url: str = ""
    llm_base_url: str = ""
    llm_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    llm_api_key: str = "local"
    ollama_base_url: str = ""
    ollama_model: str = "qwen2.5:7b"
    ollama_model_explicit: bool = False
    tts_url: str = ""
    tts_sample_rate: int = 24_000
    tts_voice: str = ""
    playback_speed: float = 1.15
    mlx_tts_model: str = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
    mlx_ref_audio: str = ""
    mlx_ref_text: str = ""
    mlx_asr_model: str = ""
    vad_model_path: str = ""
    input_sample_rate: int = 16_000
    vad_threshold: float = 0.5
    silence_ms: int = 320
    fast_silence_ms: int = 220
    hold_silence_ms: int = 500
    min_speech_ms: int = 160
    pre_roll_ms: int = 256
    barge_in_frames: int = 2
    barge_in_grace_ms: int = 250
    persona: str = "assistant"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    welcome_message: str = PERSONA_PRESETS["assistant"]["welcome"]
    max_history_turns: int = 16
    asr_finish_timeout_s: float = 2.0
    svad_veto_wait_ms: int = 200
    asr_context_timeout_ms: int = 150
    asr_hotwords: tuple[str, ...] = ()
    llm_temperature: float = 0.4
    llm_max_tokens: int = 220
    first_clause_short_cut: bool = True
    first_clause_min_chars: int = 2
    first_clause_max_chars: int = 14
    local_first_clause_max_cjk_chars: int = 6
    next_clause_soft_chars: int = 24
    tts_clause_queue_size: int = 16

    def __post_init__(self) -> None:
        self.profile = self.profile.strip().lower()
        if self.profile and self.profile not in SUPPORTED_PROFILES:
            self.profile = ""
        if self.mode not in SUPPORTED_MODES:
            self.mode = "auto"
        self.asr_url = self.asr_url or _build_url("ws", "127.0.0.1", 18302, "/ws/asr")
        self.llm_base_url = self.llm_base_url or _build_url("http", "127.0.0.1", 18301, "/v1")
        self.ollama_base_url = self.ollama_base_url or _build_url("http", "127.0.0.1", 11434, "/v1")
        self.tts_url = self.tts_url or _build_url("ws", "127.0.0.1", 18202, "/v1/audio/stream")
        self.refresh_vad_model()
        self.fast_silence_ms = min(self.fast_silence_ms, self.silence_ms)
        self.hold_silence_ms = max(self.hold_silence_ms, self.silence_ms)
        self.playback_speed = max(0.8, min(1.6, float(self.playback_speed)))
        self.first_clause_min_chars = max(1, int(self.first_clause_min_chars))
        self.first_clause_max_chars = max(self.first_clause_min_chars, int(self.first_clause_max_chars))
        self.local_first_clause_max_cjk_chars = max(3, int(self.local_first_clause_max_cjk_chars))
        self.next_clause_soft_chars = max(4, int(self.next_clause_soft_chars))
        self.tts_clause_queue_size = max(1, int(self.tts_clause_queue_size))

    def active_model(self, mode: str) -> str:
        return self.ollama_model if str(mode).startswith("local-") else self.llm_model

    def refresh_vad_model(self) -> None:
        if not self.vad_model_path or not Path(self.vad_model_path).exists():
            self.vad_model_path = resolve_vad_model(self.models_dir)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "profile": self.profile, "enable_tools": self.enable_tools, "llm_model": self.llm_model,
            "tts_voice": self.tts_voice, "tts_sample_rate": self.tts_sample_rate, "playback_speed": self.playback_speed,
            "mlx_tts_model": self.mlx_tts_model,
            "persona": self.persona, "system_prompt": self.system_prompt, "welcome_message": self.welcome_message,
            "silence_ms": self.silence_ms, "fast_silence_ms": self.fast_silence_ms, "hold_silence_ms": self.hold_silence_ms,
            "vad_threshold": self.vad_threshold, "barge_in_frames": self.barge_in_frames,
            "llm_temperature": self.llm_temperature, "llm_max_tokens": self.llm_max_tokens,
            "first_clause_short_cut": self.first_clause_short_cut,
            "first_clause_min_chars": self.first_clause_min_chars,
            "first_clause_max_chars": self.first_clause_max_chars,
            "local_first_clause_max_cjk_chars": self.local_first_clause_max_cjk_chars,
            "next_clause_soft_chars": self.next_clause_soft_chars,
            "tts_clause_queue_size": self.tts_clause_queue_size,
        }

    def save_user_config(self, path: Path | None = None) -> Path:
        target = path or default_user_config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_public_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)
        return target

    @classmethod
    def load_user_config(cls, path: Path | None = None) -> dict[str, Any]:
        target = path or default_user_config_path()
        if not target.exists():
            return {}
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    @classmethod
    def from_env(cls, *, user_config_path: Path | None = None) -> VoiceConfig:
        saved = cls.load_user_config(user_config_path)

        def _env_or(key: str, saved_key: str, default: Any) -> Any:
            val = os.getenv(key)
            if val is not None and val != "":
                return val
            return saved.get(saved_key, default)

        persona = str(_env_or("OVA_PERSONA", "persona", "assistant"))
        preset = PERSONA_PRESETS.get(persona, PERSONA_PRESETS["assistant"])
        sil = int(_env_or("OVA_SILENCE_MS", "silence_ms", 320))
        enable_raw = _env_or("OVA_ENABLE_TOOLS", "enable_tools", True)
        enable_tools = enable_raw if isinstance(enable_raw, bool) else str(enable_raw).strip().lower() not in {"0", "false", "no", "off"}
        profile_raw = str(_env_or("OVA_PROFILE", "profile", "")).strip().lower()
        mode_env = os.getenv("OVA_MODE")
        raw_mode = mode_env if mode_env else ("auto" if os.getenv("OVA_PROFILE") else _env_or("OVA_MODE", "mode", "auto"))
        return cls(
            host=os.getenv("OVA_HOST") or "127.0.0.1",
            port=int(os.getenv("OVA_PORT") or "8766"),
            mode=str(raw_mode).strip().lower(),
            profile=profile_raw if profile_raw in SUPPORTED_PROFILES else "",
            enable_tools=enable_tools,
            models_dir=os.getenv("OVA_MODELS_DIR") or "",
            log_dir=os.getenv("OVA_LOG_DIR") or "",
            asr_url=os.getenv("OVA_ASR_URL") or "",
            llm_base_url=os.getenv("OVA_LLM_BASE_URL") or "",
            llm_model=str(_env_or("OVA_LLM_MODEL", "llm_model", "Qwen/Qwen3-4B-Instruct-2507")),
            llm_api_key=os.getenv("OVA_LLM_API_KEY") or "local",
            ollama_base_url=os.getenv("OVA_OLLAMA_BASE_URL") or "",
            ollama_model=os.getenv("OVA_OLLAMA_MODEL") or "qwen2.5:7b",
            ollama_model_explicit=bool(os.getenv("OVA_OLLAMA_MODEL")),
            tts_url=os.getenv("OVA_TTS_URL") or "",
            tts_sample_rate=int(_env_or("OVA_TTS_SAMPLE_RATE", "tts_sample_rate", 24000)),
            tts_voice=str(_env_or("OVA_TTS_VOICE", "tts_voice", "")),
            playback_speed=float(_env_or("OVA_PLAYBACK_SPEED", "playback_speed", 1.15)),
            mlx_tts_model=str(_env_or("OVA_MLX_TTS_MODEL", "mlx_tts_model", "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit")),
            mlx_ref_audio=str(_env_or("OVA_MLX_REF_AUDIO", "mlx_ref_audio", "")),
            mlx_ref_text=str(_env_or("OVA_MLX_REF_TEXT", "mlx_ref_text", "")),
            mlx_asr_model=str(_env_or("OVA_MLX_ASR_MODEL", "mlx_asr_model", "")),
            vad_model_path=os.getenv("OVA_VAD_MODEL") or "",
            vad_threshold=float(_env_or("OVA_VAD_THRESHOLD", "vad_threshold", 0.5)),
            silence_ms=sil,
            fast_silence_ms=int(os.getenv("OVA_FAST_SILENCE_MS") or str(max(160, sil - 100))),
            hold_silence_ms=int(os.getenv("OVA_HOLD_SILENCE_MS") or str(min(700, sil + 180))),
            barge_in_frames=int(_env_or("OVA_BARGE_IN_FRAMES", "barge_in_frames", 2)),
            persona=persona if persona in PERSONA_PRESETS else "assistant",
            system_prompt=str(_env_or("OVA_SYSTEM_PROMPT", "system_prompt", preset["prompt"])),
            welcome_message=str(_env_or("OVA_WELCOME_MESSAGE", "welcome_message", preset["welcome"])),
            first_clause_short_cut=(
                v if isinstance(v := _env_or("OVA_FIRST_CLAUSE_SHORT_CUT", "first_clause_short_cut", True), bool)
                else str(v).strip().lower() not in {"0", "false", "no", "off"}
            ),
            first_clause_min_chars=int(_env_or("OVA_FIRST_CLAUSE_MIN_CHARS", "first_clause_min_chars", 2)),
            first_clause_max_chars=int(_env_or("OVA_FIRST_CLAUSE_MAX_CHARS", "first_clause_max_chars", 14)),
            local_first_clause_max_cjk_chars=int(_env_or("OVA_LOCAL_FIRST_CLAUSE_MAX_CJK_CHARS", "local_first_clause_max_cjk_chars", 6)),
            next_clause_soft_chars=int(_env_or("OVA_NEXT_CLAUSE_SOFT_CHARS", "next_clause_soft_chars", 24)),
            tts_clause_queue_size=int(_env_or("OVA_TTS_CLAUSE_QUEUE_SIZE", "tts_clause_queue_size", 16)),
        )
