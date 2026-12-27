"""AI-assisted quick configuration and telemetry-driven auto-optimizer."""

from __future__ import annotations

from typing import Any

from .config import PERSONA_PRESETS, VoiceConfig
from .hardware import HardwareProfile


def optimize_config(
    goal: str,
    *,
    config: VoiceConfig,
    hw: HardwareProfile,
    telemetry_snapshot: dict[str, Any] | None = None,
    local_models: dict[str, bool] | None = None,
    ports: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Generate a targeted, explainable configuration patch from a user goal and live telemetry."""
    raw = (goal or "").strip()
    lowered = raw.lower()
    patch: dict[str, Any] = {}
    reasons: list[str] = []
    preset_label = "AI 智能诊断优化"
    models = local_models or {}
    port_map = ports or {}

    if any(k in lowered for k in ("极速", "低延迟", "快", "fast", "speed", "latency")):
        preset_label = "极速低延迟"
        patch["silence_ms"] = 220
        patch["barge_in_frames"] = 2
        patch["playback_speed"] = 1.25
        patch["vad_threshold"] = 0.45
        reasons.append("将停顿判定缩短至 220ms，首音触发更快。")
        reasons.append("语速调整为 1.25x，打断保持 2 帧（64ms）高灵敏度。")

    elif any(k in lowered for k in ("防误打断", "稳重", "安静", "noisy", "stable", "calm")):
        preset_label = "稳重防误打断"
        patch["silence_ms"] = 460
        patch["barge_in_frames"] = 4
        patch["vad_threshold"] = 0.65
        patch["playback_speed"] = 1.05
        reasons.append("将 VAD 阈值提高到 0.65、打断帧数提高到 4 帧（128ms），过滤环境杂音与呼吸声。")
        reasons.append("将停顿容忍延长至 460ms，思考停顿不易被抢答。")

    elif any(k in lowered for k in ("本地", "离线", "省内存", "local", "offline", "lite")):
        preset_label = "纯本地轻量模式"
        if models.get("kokoro") and models.get("x_asr") and hw.tier in {"standard", "pro"}:
            patch["mode"] = "local-onnx"
            reasons.append(f"检测到本机为 {hw.tier.upper()} 档且已就绪本地 x-asr + Kokoro ONNX 模型，切换至 local-onnx 模式。")
        else:
            patch["mode"] = "local-lite"
            reasons.append("切换至 local-lite 零显存轻量模式，常驻内存低于 100 MB。")
        patch["enable_tools"] = True
        reasons.append("已开启本地工具箱（时间/计算/备忘/倒计时/硬件状态）。")

    elif any(k in lowered for k in ("技术", "架构", "面试", "代码", "tech", "engineer")):
        preset_label = "技术架构顾问"
        patch["persona"] = "tech"
        patch["silence_ms"] = 380
        patch["playback_speed"] = 1.15
        patch["enable_tools"] = True
        reasons.append("切换为“技术顾问”人设，回答直奔架构取舍与工程瓶颈。")
        reasons.append("停顿容忍设为 380ms，适合边思考边讲复杂技术问题。")

    elif any(k in lowered for k in ("英语", "英文", "english", "口语")):
        preset_label = "English 口语陪练"
        patch["persona"] = "english"
        patch["silence_ms"] = 400
        patch["playback_speed"] = 1.0
        reasons.append("切换为 English 口语搭档，语速调至 1.0x 方便听清发音与连读。")

    elif any(k in lowered for k in ("搭子", "闲聊", "陪伴", "轻松", "companion")):
        preset_label = "轻松聊天搭子"
        patch["persona"] = "companion"
        patch["silence_ms"] = 300
        patch["playback_speed"] = 1.15
        reasons.append("切换为“轻松搭子”人设，对话节奏更自然松弛。")

    else:
        # Telemetry-driven automatic diagnosis
        stats = (telemetry_snapshot or {}).get("stats") or {}
        p50 = float(stats.get("p50_e2e_ms") or 0.0)
        barge_ins = int(stats.get("barge_in_count") or 0)
        rounds = int(stats.get("round_count") or 0)
        errors = int(stats.get("error_count") or 0)

        if p50 > 1100.0:
            new_sil = max(220, config.silence_ms - 80)
            patch["silence_ms"] = new_sil
            patch["playback_speed"] = max(config.playback_speed, 1.2)
            reasons.append(f"近 {rounds} 轮中位首音延迟 {p50:.0f}ms 偏高，已将停顿阈值收紧至 {new_sil}ms。")
        elif p50 > 0:
            reasons.append(f"近 {rounds} 轮中位首音延迟 {p50:.0f}ms，处于流畅区间。")

        if rounds >= 2 and barge_ins >= max(2, rounds // 2):
            patch["barge_in_frames"] = min(4, config.barge_in_frames + 1)
            patch["vad_threshold"] = round(min(0.68, config.vad_threshold + 0.08), 2)
            reasons.append(
                f"检测到较高打断频率（{barge_ins} 次），已微调打断防抖帧数至 {patch['barge_in_frames']}、VAD 阈值至 {patch['vad_threshold']}。"
            )

        if errors > 0 and not port_map.get("remote_tts", True):
            patch["mode"] = "local-onnx" if models.get("kokoro") else "local-lite"
            reasons.append(f"检测到远端 TTS 异常（{errors} 次错误），建议切回本地 {patch['mode']} 保障稳定。")

        if not patch:
            # Baseline hardware-adaptive tuning
            if hw.tier == "pro":
                patch["silence_ms"] = 280
                patch["barge_in_frames"] = 2
                patch["playback_speed"] = 1.15
                patch["enable_tools"] = True
                reasons.append(
                    f"基于当前 {hw.chip} ({hw.ram_gb}GB · PRO 档) 硬件能力，已套用低延迟均衡配置（280ms 停顿 / 64ms 打断 / 本地工具开启）。"
                )
            elif hw.tier == "standard":
                patch["silence_ms"] = 320
                patch["barge_in_frames"] = 2
                patch["playback_speed"] = 1.15
                patch["enable_tools"] = True
                reasons.append(f"基于当前 STANDARD 档设备（{hw.ram_gb}GB RAM），已套用标准流畅配置。")
            else:
                patch["mode"] = "local-lite"
                patch["silence_ms"] = 340
                patch["enable_tools"] = True
                reasons.append(f"基于当前 LITE 档设备（{hw.ram_gb}GB RAM），已启用低内存轻量配置。")

    if "persona" in patch and patch["persona"] not in PERSONA_PRESETS:
        patch.pop("persona", None)

    return {
        "preset": preset_label,
        "goal": raw or "auto-diagnose",
        "patch": patch,
        "reasons": reasons,
    }
