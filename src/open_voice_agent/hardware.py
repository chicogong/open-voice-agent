"""Zero-dependency hardware profiler, tier classifier, and live resource monitor."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import platform
import resource
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Literal

DeviceTier = Literal["lite", "standard", "pro"]
RunMode = Literal["auto", "remote", "local-onnx", "local-lite", "local-mlx", "hybrid"]

_TIER_STACKS: dict[tuple[DeviceTier, bool], dict[str, str]] = {
    ("pro", True): {"asr": "Qwen3-ASR-0.6B (MLX) / x-asr (ONNX)", "llm": "Qwen3-4B / 8B (MLX/Ollama)", "tts": "VoxCPM2 (48kHz MLX) / Kokoro (ONNX)", "est_local_ram_gb": "4 - 12 GB"},
    ("pro", False): {"asr": "Paraformer-Streaming / Qwen3-ASR", "llm": "Qwen3-4B / 8B (vLLM)", "tts": "CosyVoice3-0.5B / VoxCPM2", "est_local_ram_gb": "10 - 16 GB VRAM"},
    ("standard", True): {"asr": "x-asr / SenseVoice-Small (ONNX)", "llm": "Qwen3-4B (Ollama 4-bit)", "tts": "Kokoro-82M (ONNX) / Qwen3-TTS-0.6B", "est_local_ram_gb": "3 - 6 GB"},
    ("standard", False): {"asr": "x-asr / SenseVoice-Small (ONNX)", "llm": "Qwen3-4B (Ollama 4-bit)", "tts": "Kokoro-82M (ONNX) / CosyVoice3-0.5B", "est_local_ram_gb": "3 - 6 GB"},
    ("lite", True): {"asr": "Sherpa-ONNX / Cloud ASR", "llm": "Cloud API or Ollama 1.7B", "tts": "macOS Say / Kokoro-82M / Edge-TTS", "est_local_ram_gb": "0.2 - 1.5 GB"},
    ("lite", False): {"asr": "Sherpa-ONNX / Cloud ASR", "llm": "Cloud API or Ollama 1.7B", "tts": "Kokoro-82M / Edge-TTS", "est_local_ram_gb": "0.2 - 1.5 GB"},
}


@dataclass(slots=True)
class HardwareProfile:
    os_name: str
    arch: str
    cpu_cores: int
    ram_gb: float
    chip: str
    gpu_name: str
    vram_gb: float
    tier: DeviceTier
    runtimes: dict[str, bool]
    recommended_mode: str
    recommended_stack: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sysctl(key: str) -> str:
    exe = shutil.which("sysctl") if sys.platform == "darwin" else None
    if not exe:
        return ""
    try:
        return subprocess.check_output([exe, "-n", key], stderr=subprocess.DEVNULL, timeout=1.5).decode("utf-8", "ignore").strip()  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return ""


def _detect_ram_gb() -> float:
    raw = _sysctl("hw.memsize")
    if raw.isdigit():
        return round(int(raw) / (1024**3), 1)
    try:
        return round((os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / (1024**3), 1)
    except (ValueError, OSError, AttributeError):
        return 8.0


def _detect_nvidia_gpu() -> tuple[str, float]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "", 0.0
    try:
        out = subprocess.check_output([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL, timeout=2.0).decode("utf-8", "ignore").splitlines()  # noqa: S603
        if out and "," in out[0]:
            name, mb = [p.strip() for p in out[0].split(",", 1)]
            return name, round(float(mb) / 1024.0, 1)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return "", 0.0


def classify_tier(*, arch: str, ram_gb: float, vram_gb: float, os_name: str) -> DeviceTier:
    if os_name == "Darwin" and arch in {"arm64", "aarch64"}:
        return "pro" if ram_gb >= 24.0 else ("standard" if ram_gb >= 16.0 else "lite")
    if vram_gb >= 16.0:
        return "pro"
    return "standard" if (vram_gb >= 8.0 or ram_gb >= 24.0) else "lite"


def detect_hardware() -> HardwareProfile:
    os_name, arch = platform.system(), platform.machine()
    ram_gb = _detect_ram_gb()
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or arch
    gpu_name, vram_gb = _detect_nvidia_gpu()
    is_as = os_name == "Darwin" and arch in {"arm64", "aarch64"}
    if is_as and not gpu_name:
        gpu_name, vram_gb = f"{chip} Unified Metal GPU", ram_gb
    pkgs = ("onnxruntime", "sherpa_onnx", "mlx", "mlx_audio", "mlx_lm", "edge_tts", "kokoro")
    runtimes = {p: importlib.util.find_spec(p) is not None for p in pkgs}
    runtimes["ollama"] = shutil.which("ollama") is not None
    runtimes["macos_say"] = sys.platform == "darwin" and shutil.which("say") is not None
    tier = classify_tier(arch=arch, ram_gb=ram_gb, vram_gb=vram_gb, os_name=os_name)
    rec = (
        "local-mlx" if runtimes["mlx_audio"] and is_as and ram_gb >= 16.0
        else ("local-onnx" if runtimes["sherpa_onnx"] and tier in {"standard", "pro"} else ("local-lite" if runtimes["macos_say"] else "remote"))
    )
    return HardwareProfile(
        os_name=os_name, arch=arch, cpu_cores=os.cpu_count() or 4, ram_gb=ram_gb, chip=chip,
        gpu_name=gpu_name, vram_gb=vram_gb, tier=tier, runtimes=runtimes,
        recommended_mode=rec, recommended_stack=_TIER_STACKS[(tier, is_as)],
    )


def probe_tcp(host: str, port: int, *, timeout_s: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


async def probe_tcp_async(host: str, port: int, *, timeout_s: float = 0.15) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout_s)
        writer.close()
        await writer.wait_closed()
        return True
    except (OSError, TimeoutError):
        return False


def get_process_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def get_resource_snapshot(*, hw: HardwareProfile | None = None, mode: str = "remote") -> dict[str, Any]:
    p = hw or detect_hardware()
    return {"mode": mode, "tier": p.tier, "chip": p.chip, "ram_gb": p.ram_gb, "cpu_cores": p.cpu_cores, "process_rss_mb": get_process_rss_mb()}


def resolve_profile_mode(profile: str, hw: HardwareProfile, *, local_onnx_ready: bool = False) -> str:
    """Resolve a CLI/config profile (e.g. `local`) to a concrete runtime mode without remote fallback."""
    norm = profile.strip().lower()
    if norm in {"local-mlx", "local-onnx", "local-lite", "remote", "auto"}:
        return norm
    if norm == "local":
        is_as = hw.os_name == "Darwin" and hw.arch in {"arm64", "aarch64"}
        if is_as and hw.runtimes.get("mlx_audio") and hw.tier in {"standard", "pro"}:
            return "local-mlx"
        if local_onnx_ready and hw.tier in {"standard", "pro"}:
            return "local-onnx"
        return "local-lite"
    return "auto"


def resolve_auto_mode(
    requested: str, hw: HardwareProfile, *, remote_llm_up: bool, remote_tts_up: bool, ollama_up: bool, local_onnx_ready: bool = False
) -> str:
    if requested != "auto":
        return requested
    if remote_llm_up and remote_tts_up:
        return "remote"
    if hw.runtimes.get("mlx_audio") and hw.tier in {"standard", "pro"}:
        return "local-mlx"
    if local_onnx_ready and hw.tier in {"standard", "pro"}:
        return "local-onnx"
    return "local-lite" if (ollama_up or hw.runtimes.get("macos_say")) else "remote"


def format_doctor_report(
    hw: HardwareProfile, *, active_mode: str, ports: dict[str, bool], ollama_model: str = "qwen3:4b-instruct"
) -> str:
    st = hw.recommended_stack
    if ports.get("remote_llm") and ports.get("remote_tts"):
        hint = "Ready! Run: ova --mode auto (or ova --profile local for pure offline)"
    elif active_mode.startswith("local-") and not ports.get("ollama"):
        hint = f"Start Ollama first: ollama serve && ollama pull {ollama_model}" if hw.runtimes.get("ollama") else "Install Ollama or configure OVA_LLM_BASE_URL for LLM replies"
    else:
        hint = f"Ready! Run: ova --profile local (active mode={active_mode})"
    return "\n".join([
        "Open Voice Agent — Hardware & Mode Doctor",
        f"  Device     : {hw.chip} ({hw.os_name}/{hw.arch}, {hw.cpu_cores} cores, {hw.ram_gb} GB RAM)",
        f"  Accelerator: {hw.gpu_name or 'CPU only'}" + (f" ({hw.vram_gb} GB)" if hw.vram_gb else ""),
        f"  Tier       : {hw.tier.upper()}  |  Active Mode: {active_mode}  |  RSS: {get_process_rss_mb()} MB",
        f"  Stack      : ASR={st['asr']} | LLM={st['llm']} | TTS={st['tts']} ({st['est_local_ram_gb']})",
        "  Runtimes   : " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in hw.runtimes.items()),
        "  Ports      : " + ", ".join(f"{k}={'UP' if v else 'down'}" for k, v in ports.items()),
        f"  Next Step  : {hint}",
    ])
