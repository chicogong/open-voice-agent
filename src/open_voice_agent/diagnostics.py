"""Read-only checks for the recommended local physical-voice path."""

from __future__ import annotations

import errno
import importlib.util
import json
import platform
import shutil
import socket
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from open_voice_agent.asr.model_store import default_x_asr_model_dir, ensure_x_asr_model
from open_voice_agent.tts.model_store import default_kokoro_model_dir, verify_kokoro_model
from open_voice_agent.vad.model_store import default_model_path, ensure_silero_model

RECOMMENDED_HOST = "127.0.0.1"
RECOMMENDED_PORT = 8765
RECOMMENDED_OLLAMA_URL = "http://127.0.0.1:11434"
RECOMMENDED_LLM_MODEL = "qwen3:4b-instruct"
RECOMMENDED_TTS_SPEAKER = 30
RECOMMENDED_TTS_SPEED = 1.0

CheckStatus = Literal["pass", "fail", "manual"]


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    name: str
    status: CheckStatus
    detail: str
    remedy: str | None = None


@dataclass(frozen=True, slots=True)
class DoctorReport:
    ready: bool
    profile: dict[str, object]
    checks: tuple[DoctorCheck, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "ready": self.ready,
            "profile": self.profile,
            "checks": [asdict(check) for check in self.checks],
        }


def run_local_doctor(
    *,
    host: str = RECOMMENDED_HOST,
    port: int = RECOMMENDED_PORT,
    ollama_url: str = RECOMMENDED_OLLAMA_URL,
    llm_model: str = RECOMMENDED_LLM_MODEL,
) -> DoctorReport:
    """Inspect the fixed local profile without downloading or changing anything."""
    checks = [
        _python_check(),
        _platform_check(),
        _executable_check("uv", "install uv: https://docs.astral.sh/uv/"),
        _executable_check("ollama", "install Ollama: https://ollama.com/"),
        _module_check(),
        _model_check(
            "Silero VAD",
            default_model_path(),
            ensure_silero_model,
            "uv run ova vad download",
        ),
        _model_check(
            "X-ASR",
            default_x_asr_model_dir(),
            ensure_x_asr_model,
            "uv run ova asr download",
        ),
        _model_check(
            "Kokoro TTS",
            default_kokoro_model_dir(),
            verify_kokoro_model,
            "uv run ova tts download",
        ),
        _ollama_check(ollama_url, llm_model),
        _port_check(host, port),
        DoctorCheck(
            "physical audio",
            "manual",
            "browser microphone permission and audible speaker output must be confirmed by the user",
        ),
    ]
    profile: dict[str, object] = {
        "host": host,
        "port": port,
        "llm": llm_model,
        "tts_speaker": RECOMMENDED_TTS_SPEAKER,
        "tts_speed": RECOMMENDED_TTS_SPEED,
        "python": platform.python_version(),
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
    }
    return DoctorReport(
        ready=all(check.status != "fail" for check in checks),
        profile=profile,
        checks=tuple(checks),
    )


def format_doctor_report(report: DoctorReport) -> str:
    lines = ["Open Voice Agent local doctor"]
    for check in report.checks:
        lines.append(f"[{check.status.upper():6}] {check.name}: {check.detail}")
        if check.remedy:
            lines.append(f"         fix: {check.remedy}")
    verdict = "READY for local start; physical audio remains a user-controlled check."
    if not report.ready:
        verdict = "NOT READY; complete the failed checks, then run `uv run ova doctor` again."
    lines.append(verdict)
    return "\n".join(lines)


def doctor_json(report: DoctorReport) -> str:
    return json.dumps(report.as_dict(), ensure_ascii=False, indent=2)


def _python_check() -> DoctorCheck:
    version = sys.version_info[:2]
    supported = (3, 10) <= version <= (3, 13)
    return DoctorCheck(
        "Python",
        "pass" if supported else "fail",
        platform.python_version(),
        None if supported else "use Python 3.10-3.13",
    )


def _platform_check() -> DoctorCheck:
    name = platform.system()
    supported = name in {"Darwin", "Linux"}
    return DoctorCheck(
        "platform",
        "pass" if supported else "fail",
        f"{name} {platform.machine()}",
        None if supported else "use macOS or Linux for the current local baseline",
    )


def _executable_check(name: str, remedy: str) -> DoctorCheck:
    present = shutil.which(name) is not None
    return DoctorCheck(
        name,
        "pass" if present else "fail",
        "available" if present else "not found",
        None if present else remedy,
    )


def _module_check() -> DoctorCheck:
    required = ("aiohttp", "numpy", "onnxruntime", "sherpa_onnx", "soxr")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    return DoctorCheck(
        "Python extras",
        "fail" if missing else "pass",
        f"missing: {', '.join(missing)}" if missing else "browser, ASR, LLM and TTS imports available",
        (
            "uv sync --frozen --extra browser --extra asr --extra llm --extra tts"
            if missing
            else None
        ),
    )


def _model_check(
    name: str,
    path: Path,
    verifier: Callable[[Path | None], Path],
    remedy: str,
) -> DoctorCheck:
    if not path.exists():
        return DoctorCheck(name, "fail", "cache missing", remedy)
    try:
        verifier(path)
    except (OSError, RuntimeError) as error:
        return DoctorCheck(name, "fail", f"cache verification failed: {type(error).__name__}", remedy)
    return DoctorCheck(name, "pass", f"verified at {_private_path(path)}")


def _ollama_check(base_url: str, model: str) -> DoctorCheck:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=2) as response:  # noqa: S310
            payload = json.load(response)
    except (OSError, ValueError, urllib.error.URLError):
        return DoctorCheck("Ollama", "fail", "local service is not reachable", "run `ollama serve`")
    models = payload.get("models", []) if isinstance(payload, dict) else []
    names = {
        value
        for item in models
        if isinstance(item, dict)
        for value in (item.get("name"), item.get("model"))
        if isinstance(value, str)
    }
    if model not in names:
        return DoctorCheck("Ollama", "fail", f"service is ready but {model} is missing", f"ollama pull {model}")
    return DoctorCheck("Ollama", "pass", f"local service and {model} are ready")


def _port_check(host: str, port: int) -> DoctorCheck:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((host, port))
    except OSError as error:
        if error.errno in {errno.EACCES, errno.EPERM}:
            return DoctorCheck(
                "browser port",
                "fail",
                f"permission denied while probing {host}:{port}",
                "run the local server in an environment that permits loopback listeners",
            )
        return DoctorCheck(
            "browser port",
            "fail",
            f"{host}:{port} is already in use",
            "stop the existing local listener",
        )
    finally:
        probe.close()
    return DoctorCheck("browser port", "pass", f"{host}:{port} is available")


def _private_path(path: Path) -> str:
    try:
        return str(Path("~") / path.resolve().relative_to(Path.home().resolve()))
    except ValueError:
        return path.name
