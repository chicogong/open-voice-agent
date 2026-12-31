"""Tests for `--profile local` shortcut, local-mlx startup prewarm, and deterministic local E2E."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import make_mocked_request

from open_voice_agent import server as srv
from open_voice_agent.backends import LOCAL_VOICE_PRESETS
from open_voice_agent.config import DEFAULT_LOCAL_OLLAMA_MODEL, VoiceConfig
from open_voice_agent.hardware import HardwareProfile, resolve_profile_mode
from open_voice_agent.server import apply_profile, create_app, main


def _hw(*, os_name: str = "Darwin", arch: str = "arm64", ram_gb: float = 36.0, tier: str = "pro", mlx_audio: bool = True) -> HardwareProfile:
    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_cores=12,
        ram_gb=ram_gb,
        chip="Apple M3 Pro" if os_name == "Darwin" else "x86_64",
        gpu_name="Metal",
        vram_gb=ram_gb,
        tier=tier,  # type: ignore[arg-type]
        runtimes={"mlx_audio": mlx_audio, "sherpa_onnx": True, "ollama": True, "macos_say": os_name == "Darwin"},
        recommended_mode="local-mlx" if mlx_audio else "local-onnx",
        recommended_stack={"asr": "x-asr", "llm": "qwen3:4b-instruct", "tts": "Qwen3-TTS", "est_local_ram_gb": "4 - 8 GB"},
    )


def test_resolve_profile_mode_for_apple_silicon_and_fallbacks() -> None:
    assert resolve_profile_mode("local", _hw(mlx_audio=True), local_onnx_ready=True) == "local-mlx"
    assert resolve_profile_mode("local", _hw(mlx_audio=False), local_onnx_ready=True) == "local-onnx"
    assert resolve_profile_mode("local", _hw(mlx_audio=False), local_onnx_ready=False) == "local-lite"
    assert resolve_profile_mode("local", _hw(os_name="Linux", arch="x86_64", mlx_audio=True), local_onnx_ready=True) == "local-onnx"
    assert resolve_profile_mode("local-onnx", _hw(mlx_audio=True), local_onnx_ready=True) == "local-onnx"


def test_apply_profile_and_env_override_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = VoiceConfig(log_dir=str(tmp_path), vad_model_path="")
    mode = apply_profile(
        cfg,
        "local",
        hw=_hw(mlx_audio=True),
        local_models={"x_asr": True, "kokoro": True},
        explicit_ollama_model=False,
    )
    assert mode == "local-mlx"
    assert cfg.profile == "local"
    assert cfg.ollama_model == DEFAULT_LOCAL_OLLAMA_MODEL
    assert cfg.tts_voice == "Vivian"

    # Explicit mode overrides profile mode selection while preserving local ollama default
    cfg2 = VoiceConfig(mode="local-onnx", log_dir=str(tmp_path), vad_model_path="")
    mode2 = apply_profile(
        cfg2,
        "local",
        hw=_hw(mlx_audio=True),
        local_models={"x_asr": True, "kokoro": True},
        explicit_mode=True,
        explicit_ollama_model=False,
    )
    assert mode2 == "local-onnx"
    assert cfg2.ollama_model == DEFAULT_LOCAL_OLLAMA_MODEL

    # OVA_PROFILE=local works via VoiceConfig.from_env without stale saved mode interference
    monkeypatch.setenv("OVA_PROFILE", "local")
    monkeypatch.delenv("OVA_MODE", raising=False)
    monkeypatch.delenv("OVA_OLLAMA_MODEL", raising=False)
    env_cfg = VoiceConfig.from_env(user_config_path=tmp_path / "missing.json")
    assert env_cfg.profile == "local"
    assert env_cfg.mode == "auto"


def test_cli_profile_local_doctor_and_model_routing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    captured_cfg: list[VoiceConfig] = []

    monkeypatch.setattr(srv, "detect_hardware", lambda: _hw(mlx_audio=True))
    monkeypatch.setattr(srv, "inspect_local_models", lambda _d="": {"models_dir": str(tmp_path), "silero_vad": True, "x_asr": True, "kokoro": True})
    monkeypatch.setattr(srv, "_probe_services_sync", lambda _cfg: {"remote_asr": True, "remote_llm": True, "remote_tts": True, "ollama": True})

    main(["--profile", "local", "--doctor", "--models-dir", str(tmp_path), "--log-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "Active Mode: local-mlx" in out
    assert "Profile    : local" in out
    assert "qwen3:4b-instruct" in out

    # Non-doctor invocation routes --model into ollama_model when local profile is active
    monkeypatch.setattr(srv, "create_app", lambda cfg: captured_cfg.append(cfg) or object())  # type: ignore[arg-type, return-value]
    monkeypatch.setattr(srv.web, "run_app", lambda *_a, **_kw: None)
    main(["--profile", "local", "--model", "qwen3.5:9b", "--models-dir", str(tmp_path), "--log-dir", str(tmp_path)])
    assert captured_cfg
    assert captured_cfg[0].mode == "local-mlx"
    assert captured_cfg[0].ollama_model == "qwen3.5:9b"
    assert captured_cfg[0].ollama_model_explicit is True

    # --profile local --model qwen2.5:7b must NOT be overwritten inside create_app()
    captured_cfg.clear()
    main(["--profile", "local", "--model", "qwen2.5:7b", "--models-dir", str(tmp_path), "--log-dir", str(tmp_path)])
    assert captured_cfg[0].ollama_model == "qwen2.5:7b"
    assert captured_cfg[0].ollama_model_explicit is True
    app_explicit = create_app(captured_cfg[0])
    assert app_explicit[srv.CONFIG_KEY].ollama_model == "qwen2.5:7b"

    # Lazy export of apply_profile from package root
    import open_voice_agent as ova_pkg

    assert ova_pkg.apply_profile is apply_profile


def test_create_app_profile_local_prewarms_mlx_and_exposes_local_voices(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []

    class _FakeAsr:
        async def warmup(self) -> None:
            calls.append("asr_warmup")

        async def close(self) -> None:
            calls.append("asr_close")

    class _FakeTts:
        async def warmup(self) -> None:
            calls.append("tts_warmup")

        async def close(self) -> None:
            calls.append("tts_close")

    class _FakeLlm:
        async def warmup(self) -> None:
            calls.append("llm_warmup")

        async def close(self) -> None:
            calls.append("llm_close")

    async def _fake_resolve(_base: str, pref: str) -> str:
        return pref

    monkeypatch.setattr(srv, "detect_hardware", lambda: _hw(mlx_audio=True))
    monkeypatch.setattr(srv, "_probe_services_sync", lambda _cfg: {"remote_asr": True, "remote_llm": True, "remote_tts": True, "ollama": True})
    monkeypatch.setattr(srv, "inspect_local_models", lambda _d: {"models_dir": str(tmp_path), "silero_vad": True, "x_asr": True, "kokoro": True})
    monkeypatch.setattr(srv, "resolve_ollama_model", _fake_resolve)
    monkeypatch.setattr(srv, "build_asr_backend", lambda _cfg, *, mode, on_partial=None: _FakeAsr())
    monkeypatch.setattr(srv, "build_tts_backend", lambda _cfg, *, mode: _FakeTts())
    monkeypatch.setattr(srv, "build_llm_backend", lambda _cfg, *, mode: _FakeLlm())

    async def _run() -> None:
        cfg = VoiceConfig(profile="local", models_dir=str(tmp_path), log_dir=str(tmp_path), vad_model_path="")
        app = create_app(cfg)
        app.freeze()
        await app.startup()
        try:
            await asyncio.sleep(0.05)
            routes = {(r.method, r.resource.canonical): r.handler for r in app.router.routes() if r.resource}
            health_data = json.loads((await routes[("GET", "/health")](make_mocked_request("GET", "/health"))).text or "{}")
            assert health_data["mode"] == "local-mlx"
            assert health_data["profile"] == "local"
            assert health_data["warmed"] is True

            cfg_data = json.loads((await routes[("GET", "/api/config")](make_mocked_request("GET", "/api/config"))).text or "{}")
            assert cfg_data["voices"] == LOCAL_VOICE_PRESETS
            assert "local" in cfg_data["supported_profiles"]
        finally:
            await app.cleanup()

        assert "asr_warmup" in calls and "tts_warmup" in calls and "llm_warmup" in calls
        assert "asr_close" in calls and "tts_close" in calls and "llm_close" in calls

    asyncio.run(_run())


def test_verify_local_voice_e2e_deterministic_mode(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_local_voice_e2e.py"
    spec = importlib.util.spec_from_file_location("verify_local_voice_e2e", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    out_json = tmp_path / "verify_report.json"
    rc = mod.main(["--mode", "deterministic", "--json-out", str(out_json)])
    assert rc == 0
    report: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mode"] == "deterministic"
    assert report["profile"] == "local"
    assert str(report["resolved_mode"]).startswith("local-")
    assert report["turn1"]["frames"] >= 1
    assert report["turn1"]["pcm_bytes"] > 0
    assert report["turn2_barge_in"]["triggered"] is True
    assert report["telemetry_rounds"] >= 2
