"""AI-assisted quick configuration and telemetry-driven auto-optimizer."""

from __future__ import annotations

from typing import Any

from .config import PERSONA_PRESETS, VoiceConfig
from .hardware import HardwareProfile

_PRESET_RULES: list[tuple[tuple[str, ...], str, dict[str, Any], list[str]]] = [
    (
        ("极速", "低延迟", "快", "fast", "speed", "latency"),
        "极速低延迟",
        {"silence_ms": 220, "barge_in_frames": 2, "playback_speed": 1.25, "vad_threshold": 0.45},
        ["停顿判定收紧至 220ms，首音更快；语速 1.25x，打断保持 64ms 高灵敏度。"],
    ),
    (
        ("防误打断", "降噪", "防误触", "误触", "不要乱打断", "稳重", "安静", "noisy", "stable", "calm"),
        "稳重防误打断",
        {"silence_ms": 460, "barge_in_frames": 4, "vad_threshold": 0.65, "playback_speed": 1.05},
        ["VAD 阈值升至 0.65、打断防抖 4 帧（128ms），停顿容忍延长至 460ms，过滤杂音不抢答。"],
    ),
    (
        ("技术", "架构", "面试", "代码", "tech", "engineer"),
        "技术架构顾问",
        {"persona": "tech", "silence_ms": 380, "playback_speed": 1.15, "enable_tools": True},
        ["切换至“技术顾问”人设，380ms 停顿容忍，直奔架构取舍与工程瓶颈。"],
    ),
    (
        ("英语", "英文", "english", "口语"),
        "English 口语陪练",
        {"persona": "english", "silence_ms": 400, "playback_speed": 1.0},
        ["切换为 English 口语搭档，1.0x 原速便于听清发音和连读。"],
    ),
    (
        ("搭子", "闲聊", "陪伴", "轻松", "温柔", "companion"),
        "轻松聊天搭子",
        {"persona": "companion", "silence_ms": 300, "playback_speed": 1.15},
        ["切换为“轻松搭子”人设，对话节奏更松弛自然。"],
    ),
]


def optimize_config(
    goal: str,
    *,
    config: VoiceConfig,
    hw: HardwareProfile,
    telemetry_snapshot: dict[str, Any] | None = None,
    local_models: dict[str, bool] | None = None,
    ports: dict[str, bool] | None = None,
) -> dict[str, Any]:
    raw, lowered = (goal or "").strip(), (goal or "").strip().lower()
    models, port_map = local_models or {}, ports or {}

    if any(k in lowered for k in ("本地", "离线", "省内存", "local", "offline", "lite")):
        use_onnx = bool(models.get("kokoro") and models.get("x_asr") and hw.tier in {"standard", "pro"})
        mode = "local-onnx" if use_onnx else "local-lite"
        reason = (
            f"本机 {hw.tier.upper()} 档且本地 x-asr + Kokoro ONNX 已就绪，切换至 local-onnx。"
            if use_onnx
            else "切换至 local-lite 零显存轻量模式，常驻内存低于 100 MB。"
        )
        return {"preset": "纯本地轻量模式", "goal": raw, "patch": {"mode": mode, "enable_tools": True}, "reasons": [reason]}

    for keywords, label, base_patch, reasons in _PRESET_RULES:
        if any(k in lowered for k in keywords):
            patch = {k: v for k, v in base_patch.items() if k != "persona" or v in PERSONA_PRESETS}
            return {"preset": label, "goal": raw, "patch": patch, "reasons": list(reasons)}

    stats = (telemetry_snapshot or {}).get("stats") or {}
    p50, barge_ins, rounds, errors = float(stats.get("p50_e2e_ms") or 0), int(stats.get("barge_in_count") or 0), int(stats.get("round_count") or 0), int(stats.get("error_count") or 0)
    patch, reasons = {}, []

    if p50 > 1100.0:
        patch["silence_ms"] = max(220, config.silence_ms - 80)
        patch["playback_speed"] = max(config.playback_speed, 1.2)
        reasons.append(f"近 {rounds} 轮中位首音 {p50:.0f}ms 偏高，停顿收紧至 {patch['silence_ms']}ms。")
    if rounds >= 2 and barge_ins >= max(2, rounds // 2):
        patch["barge_in_frames"] = min(4, config.barge_in_frames + 1)
        patch["vad_threshold"] = round(min(0.68, config.vad_threshold + 0.08), 2)
        reasons.append(f"打断较频繁（{barge_ins} 次），防抖调至 {patch['barge_in_frames']} 帧、VAD 阈值 {patch['vad_threshold']}。")
    if errors > 0 and not port_map.get("remote_tts", True):
        patch["mode"] = "local-onnx" if models.get("kokoro") else "local-lite"
        reasons.append(f"远端 TTS 异常（{errors} 次），切换至本地 {patch['mode']}。")
    if not patch:
        sil = 280 if hw.tier == "pro" else (320 if hw.tier == "standard" else 340)
        patch = {"silence_ms": sil, "barge_in_frames": 2, "playback_speed": 1.15, "enable_tools": True}
        if hw.tier == "lite":
            patch["mode"] = "local-lite"
        reasons.append(f"基于 {hw.chip} ({hw.ram_gb}GB · {hw.tier.upper()}) 套用均衡低延迟配置（{sil}ms 停顿 / 64ms 打断）。")

    return {"preset": "AI 智能诊断优化", "goal": raw or "auto-diagnose", "patch": patch, "reasons": reasons}
