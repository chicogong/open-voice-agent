"""Zero-dependency hardware profiler, tier recommender, and live resource monitor."""

from __future__ import annotations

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


@dataclass(slots=True)
class HardwareProfile:
    """Detected host capabilities and recommended voice-agent resource tier."""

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


def _sysctl_str(key: str) -> str:
    if sys.platform != "darwin":
        return ""
    exe = shutil.which("sysctl")
    if not exe:
        return ""
    try:
        out = subprocess.check_output(  # noqa: S603
            [exe, "-n", key],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        )
        return out.decode("utf-8", errors="ignore").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _detect_ram_gb() -> float:
    if sys.platform == "darwin":
        raw = _sysctl_str("hw.memsize")
        if raw.isdigit():
            return round(int(raw) / (1024**3), 1)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024**3), 1)
    except (ValueError, OSError, AttributeError):
        pass
    return 8.0


def _detect_nvidia_gpu() -> tuple[str, float]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "", 0.0
    try:
        out = subprocess.check_output(  # noqa: S603
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        first = out.decode("utf-8", errors="ignore").strip().splitlines()
        if first and "," in first[0]:
            name, mem_mb = [p.strip() for p in first[0].split(",", 1)]
            return name, round(float(mem_mb) / 1024.0, 1)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return "", 0.0


def _detect_runtimes() -> dict[str, bool]:
    pkgs = ("onnxruntime", "sherpa_onnx", "mlx", "mlx_audio", "mlx_lm", "edge_tts", "kokoro")
    found = {pkg: importlib.util.find_spec(pkg) is not None for pkg in pkgs}
    found["ollama"] = shutil.which("ollama") is not None
    found["macos_say"] = sys.platform == "darwin" and shutil.which("say") is not None
    return found


def classify_tier(*, arch: str, ram_gb: float, vram_gb: float, os_name: str) -> DeviceTier:
    """Map host memory & accelerator capacity into lite / standard / pro tiers."""
    is_apple_silicon = os_name == "Darwin" and arch in {"arm64", "aarch64"}
    if is_apple_silicon:
        if ram_gb >= 24.0:
            return "pro"
        if ram_gb >= 16.0:
            return "standard"
        return "lite"
    if vram_gb >= 16.0:
        return "pro"
    if vram_gb >= 8.0 or ram_gb >= 24.0:
        return "standard"
    return "lite"


def _recommended_stack_for_tier(tier: DeviceTier, *, is_apple_silicon: bool) -> dict[str, Any]:
    if tier == "pro":
        if is_apple_silicon:
            return {
                "asr": "Qwen3-ASR-0.6B (MLX) / x-asr (ONNX)",
                "llm": "Qwen3-4B / Qwen3-8B (MLX or Ollama)",
                "tts": "VoxCPM2 (48kHz MLX) / Kokoro (ONNX) / Qwen3-TTS",
                "est_local_ram_gb": "4 - 12 GB",
            }
        return {
            "asr": "Paraformer-Streaming / Qwen3-ASR-1.7B",
            "llm": "Qwen3-4B / Qwen3-8B (vLLM)",
            "tts": "CosyVoice3-0.5B / VoxCPM2",
            "est_local_ram_gb": "10 - 16 GB VRAM",
        }
    if tier == "standard":
        return {
            "asr": "x-asr / SenseVoice-Small (ONNX)",
            "llm": "Qwen3-4B (Ollama 4-bit)",
            "tts": "Kokoro-82M (ONNX) / Qwen3-TTS-0.6B",
            "est_local_ram_gb": "3 - 6 GB",
        }
    return {
        "asr": "Sherpa-ONNX Streaming / Cloud ASR",
        "llm": "Cloud OpenAI-Compatible API or Ollama 1.7B",
        "tts": "macOS Native Say / Kokoro-82M / Edge-TTS",
        "est_local_ram_gb": "0.2 - 1.5 GB",
    }


def detect_hardware() -> HardwareProfile:
    """Inspect current device hardware, installed local runtimes, and recommended tier."""
    os_name = platform.system()
    arch = platform.machine()
    cpu_cores = os.cpu_count() or 4
    ram_gb = _detect_ram_gb()
    chip = _sysctl_str("machdep.cpu.brand_string") or platform.processor() or arch
    gpu_name, vram_gb = _detect_nvidia_gpu()
    is_apple_silicon = os_name == "Darwin" and arch in {"arm64", "aarch64"}
    if is_apple_silicon and not gpu_name:
        gpu_name = f"{chip} Unified Metal GPU"
        vram_gb = ram_gb

    runtimes = _detect_runtimes()
    tier = classify_tier(arch=arch, ram_gb=ram_gb, vram_gb=vram_gb, os_name=os_name)
    stack = _recommended_stack_for_tier(tier, is_apple_silicon=is_apple_silicon)

    if runtimes.get("mlx_audio") and is_apple_silicon and ram_gb >= 16.0:
        rec_mode = "local-mlx"
    elif runtimes.get("sherpa_onnx") and tier in {"standard", "pro"}:
        rec_mode = "local-onnx"
    elif runtimes.get("macos_say"):
        rec_mode = "local-lite"
    else:
        rec_mode = "remote"

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        chip=chip,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        tier=tier,
        runtimes=runtimes,
        recommended_mode=rec_mode,
        recommended_stack=stack,
    )


def probe_tcp(host: str, port: int, *, timeout_s: float = 0.25) -> bool:
    """Return True if a local/remote TCP port accepts connections within timeout_s."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def get_process_rss_mb() -> float:
    """Return current Python process peak/resident memory in MiB using stdlib resource."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 1)
    return round(rss / 1024.0, 1)


def get_resource_snapshot(
    *,
    hw: HardwareProfile | None = None,
    mode: str = "remote",
) -> dict[str, Any]:
    """Return live resource consumption and active device profile."""
    profile = hw or detect_hardware()
    return {
        "mode": mode,
        "tier": profile.tier,
        "chip": profile.chip,
        "ram_gb": profile.ram_gb,
        "cpu_cores": profile.cpu_cores,
        "process_rss_mb": get_process_rss_mb(),
    }


def resolve_auto_mode(
    requested: str,
    hw: HardwareProfile,
    *,
    remote_llm_up: bool,
    remote_tts_up: bool,
    ollama_up: bool,
    local_onnx_ready: bool = False,
) -> str:
    """Choose the best runnable mode for the current device when requested == 'auto'."""
    if requested != "auto":
        return requested
    if remote_llm_up and remote_tts_up:
        return "remote"
    if hw.runtimes.get("mlx_audio") and hw.tier in {"standard", "pro"}:
        return "local-mlx"
    if local_onnx_ready and hw.tier in {"standard", "pro"}:
        return "local-onnx"
    if ollama_up or hw.runtimes.get("macos_say"):
        return "local-lite"
    return "remote"


def format_doctor_report(
    hw: HardwareProfile,
    *,
    active_mode: str,
    ports: dict[str, bool],
) -> str:
    """Render a clean, human-readable hardware & readiness diagnostic report."""
    lines = [
        "Open Voice Agent — Hardware & Mode Doctor",
        f"  Device     : {hw.chip} ({hw.os_name}/{hw.arch}, {hw.cpu_cores} cores, {hw.ram_gb} GB RAM)",
        f"  Accelerator: {hw.gpu_name or 'CPU only'}" + (f" ({hw.vram_gb} GB)" if hw.vram_gb else ""),
        f"  Tier       : {hw.tier.upper()}  |  Active Mode: {active_mode}",
        f"  Process RSS: {get_process_rss_mb()} MB",
        "  Recommended Stack for this machine:",
        f"    ASR : {hw.recommended_stack['asr']}",
        f"    LLM : {hw.recommended_stack['llm']}",
        f"    TTS : {hw.recommended_stack['tts']}",
        f"    Est : {hw.recommended_stack['est_local_ram_gb']}",
        "  Local Runtimes: "
        + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in hw.runtimes.items()),
        "  Port Probes   : "
        + ", ".join(f"{k}={'UP' if v else 'down'}" for k, v in ports.items()),
    ]
    return "\n".join(lines)
