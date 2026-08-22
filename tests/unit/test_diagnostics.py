import io
import json
import sys
from pathlib import Path

import open_voice_agent.diagnostics as diagnostics
from open_voice_agent.diagnostics import DoctorCheck, DoctorReport


def test_format_and_json_reports_keep_manual_audio_separate() -> None:
    report = DoctorReport(
        ready=True,
        profile={"host": "127.0.0.1"},
        checks=(DoctorCheck("physical audio", "manual", "user controlled"),),
    )

    assert "physical audio" in diagnostics.format_doctor_report(report)
    assert "physical audio remains" in diagnostics.format_doctor_report(report)
    assert json.loads(diagnostics.doctor_json(report))["ready"] is True

    failed = DoctorReport(
        ready=False,
        profile={},
        checks=(DoctorCheck("Ollama", "fail", "offline", "run Ollama"),),
    )
    text = diagnostics.format_doctor_report(failed)
    assert "fix: run Ollama" in text
    assert "NOT READY" in text


def test_python_check_rejects_an_unsupported_version(monkeypatch) -> None:
    monkeypatch.setattr(sys, "version_info", (3, 14, 0))

    check = diagnostics._python_check()

    assert check.status == "fail"
    assert check.remedy == "use Python 3.10-3.13"


def test_platform_and_executable_checks(monkeypatch) -> None:
    monkeypatch.setattr(diagnostics.platform, "system", lambda: "Windows")
    monkeypatch.setattr(diagnostics.platform, "machine", lambda: "test-machine")
    assert diagnostics._platform_check().status == "fail"

    monkeypatch.setattr(diagnostics.shutil, "which", lambda name: f"/bin/{name}")
    assert diagnostics._executable_check("uv", "install").status == "pass"
    monkeypatch.setattr(diagnostics.shutil, "which", lambda name: None)
    assert diagnostics._executable_check("uv", "install").remedy == "install"


def test_module_check_lists_missing_extras(monkeypatch) -> None:
    monkeypatch.setattr(
        diagnostics.importlib.util,
        "find_spec",
        lambda name: None if name == "sherpa_onnx" else object(),
    )

    check = diagnostics._module_check()

    assert check.status == "fail"
    assert "sherpa_onnx" in check.detail


def test_model_check_never_downloads_a_missing_cache(tmp_path: Path) -> None:
    called = False

    def verifier(path):
        nonlocal called
        called = True
        return path

    check = diagnostics._model_check("model", tmp_path / "missing", verifier, "download")

    assert check.status == "fail"
    assert called is False


def test_model_check_redacts_home_and_reports_verification_failure(monkeypatch, tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model")
    monkeypatch.setattr(diagnostics.Path, "home", classmethod(lambda cls: tmp_path))
    passed = diagnostics._model_check("model", model, lambda path: path, "download")
    failed = diagnostics._model_check(
        "model",
        model,
        lambda path: (_ for _ in ()).throw(RuntimeError("checksum detail")),
        "download",
    )

    assert passed.detail == "verified at ~/model.onnx"
    assert failed.status == "fail"
    assert "checksum detail" not in failed.detail


def test_ollama_check_distinguishes_offline_and_missing_model(monkeypatch) -> None:
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(diagnostics.urllib.request, "urlopen", offline)
    assert diagnostics._ollama_check("http://127.0.0.1:11434", "model").status == "fail"

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(
        diagnostics.urllib.request,
        "urlopen",
        lambda *args, **kwargs: Response(b'{"models":[{"name":"other"}]}'),
    )
    check = diagnostics._ollama_check("http://127.0.0.1:11434", "model")
    assert check.status == "fail"
    assert check.remedy == "ollama pull model"

    monkeypatch.setattr(
        diagnostics.urllib.request,
        "urlopen",
        lambda *args, **kwargs: Response(b'{"models":[{"model":"model"}]}'),
    )
    assert diagnostics._ollama_check("http://127.0.0.1:11434", "model").status == "pass"


def test_port_check_and_private_path_without_real_socket(monkeypatch, tmp_path: Path) -> None:
    class Probe:
        def __init__(self, *, error: OSError | None = None) -> None:
            self.error = error
            self.closed = False

        def bind(self, address) -> None:
            if self.error is not None:
                raise self.error

        def close(self) -> None:
            self.closed = True

    available = Probe()
    monkeypatch.setattr(diagnostics.socket, "socket", lambda *args: available)
    assert diagnostics._port_check("127.0.0.1", 8765).status == "pass"
    assert available.closed is True

    busy = Probe(error=OSError("busy"))
    monkeypatch.setattr(diagnostics.socket, "socket", lambda *args: busy)
    assert diagnostics._port_check("127.0.0.1", 8765).status == "fail"
    assert busy.closed is True

    denied = Probe(error=PermissionError(1, "denied"))
    monkeypatch.setattr(diagnostics.socket, "socket", lambda *args: denied)
    check = diagnostics._port_check("127.0.0.1", 8765)
    assert check.detail.startswith("permission denied")
    assert denied.closed is True

    assert diagnostics._private_path(tmp_path / "outside") == "outside"


def test_local_doctor_uses_failures_for_readiness(monkeypatch) -> None:
    monkeypatch.setattr(diagnostics, "_python_check", lambda: DoctorCheck("python", "pass", "ok"))
    monkeypatch.setattr(diagnostics, "_platform_check", lambda: DoctorCheck("platform", "pass", "ok"))
    monkeypatch.setattr(diagnostics, "_executable_check", lambda *args: DoctorCheck(args[0], "pass", "ok"))
    monkeypatch.setattr(diagnostics, "_module_check", lambda: DoctorCheck("modules", "pass", "ok"))
    monkeypatch.setattr(diagnostics, "_model_check", lambda *args: DoctorCheck(args[0], "pass", "ok"))
    monkeypatch.setattr(diagnostics, "_ollama_check", lambda *args: DoctorCheck("ollama", "fail", "offline"))
    monkeypatch.setattr(diagnostics, "_port_check", lambda *args: DoctorCheck("port", "pass", "ok"))

    report = diagnostics.run_local_doctor()

    assert report.ready is False
    assert report.profile["llm"] == "qwen3:4b-instruct"
