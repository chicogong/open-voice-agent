#!/usr/bin/env python3
"""Offline Apple Silicon local voice stack benchmark (TASK-8e79e906e85ac57f).

Replays local WAV audio samples through available local voice components
(Silero VAD, Sherpa-ONNX x-asr, Kokoro int8 TTS, macOS Say TTS, optional
Ollama / mlx-lm / mlx-qwen3-asr / mlx-audio) without ever opening or
recording from a real microphone.

Usage:
    python3 scripts/benchmark_apple_silicon_voice_stack.py
    python3 scripts/benchmark_apple_silicon_voice_stack.py --models-dir .models --include-ollama
    python3 scripts/benchmark_apple_silicon_voice_stack.py --json-out /tmp/apple_silicon_bench.json
"""

from __future__ import annotations

import argparse
import dataclasses
import http.client
import importlib.util
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

DEFAULT_ZH_SAMPLE_TEXT = "你好，请用一句话介绍一下今天的天气和日程安排。"
DEFAULT_EN_SAMPLE_TEXT = "Hello, please give me a brief summary of today's schedule."

DEFAULT_ZH_FIRST_CLAUSE_SHORT = "好的没问题，"  # 6 chars (P0 CJK cap)
DEFAULT_ZH_FIRST_CLAUSE_LONG = "好的，我马上帮你整理一下。"  # 12 chars (pre-P0 baseline)
DEFAULT_EN_FIRST_CLAUSE = "Sure, I can help with that."


@dataclasses.dataclass
class StageResult:
    """Measured latency and memory metrics for one local voice stage."""

    stage: str
    backend: str
    status: str  # "ok" | "skipped" | "error"
    load_ms: float | None = None
    first_output_ms: float | None = None
    total_ms: float | None = None
    rtf: float | None = None
    rss_before_mb: float | None = None
    rss_after_mb: float | None = None
    peak_rss_mb: float | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def current_rss_mb() -> float:
    """Return current process RSS in MiB using `ps` (fallback to ru_maxrss)."""
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return round(int(out) / 1024.0, 2)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return peak_rss_mb()


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (macOS ru_maxrss is in bytes; Linux is KiB)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(raw / divisor, 2)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def detect_hardware_summary() -> dict[str, Any]:
    """Collect Apple Silicon chip, OS, and memory metadata safely."""
    chip = platform.processor() or platform.machine()
    mem_gb: float | None = None
    if sys.platform == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if brand:
                chip = brand
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            raw_mem = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if raw_mem:
                mem_gb = round(int(raw_mem) / (1024**3), 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "chip": chip,
        "memory_gb": mem_gb,
        "cpu_count": os.cpu_count() or 1,
        "python": platform.python_version(),
    }


def detect_runtimes() -> dict[str, bool]:
    """Probe installed local speech/LLM runtimes without importing heavy C extensions."""
    return {
        "onnxruntime": _has_module("onnxruntime"),
        "sherpa_onnx": _has_module("sherpa_onnx"),
        "numpy": _has_module("numpy"),
        "mlx": _has_module("mlx"),
        "mlx_lm": _has_module("mlx_lm"),
        "mlx_audio": _has_module("mlx_audio"),
        "mlx_qwen3_asr": _has_module("mlx_qwen3_asr"),
        "macos_say": bool(shutil.which("say") and shutil.which("afconvert")),
        "ollama_cli": bool(shutil.which("ollama")),
    }


def discover_models_dir(explicit: str = "") -> Path | None:
    """Locate local `.models` directory containing silero_vad.onnx / x-asr / kokoro."""
    candidates = [
        *(Path(p).expanduser() for p in (explicit, os.getenv("OVA_MODELS_DIR", "")) if p),
        Path.cwd() / ".models",
        Path(__file__).resolve().parents[1] / ".models",
        Path.home() / "Github" / "voice" / "open-voice-agent" / ".models",
    ]
    return next((p for p in candidates if p.is_dir()), None)


def read_wav_pcm16_mono(path: Path) -> tuple[bytes, int, float]:
    """Read a 16-bit mono WAV file and return (pcm_bytes, sample_rate, duration_s)."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
            raise ValueError(f"Expected 16-bit mono WAV: {path}")
        sr = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
    duration_s = len(pcm) / (2.0 * sr) if sr > 0 else 0.0
    return pcm, sr, duration_s


def write_wav_pcm16_mono(path: Path, pcm: bytes, sample_rate: int = 16_000) -> Path:
    """Write 16-bit mono PCM bytes to a WAV file."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return path


def generate_offline_wav_sample(
    text: str,
    out_wav: Path,
    *,
    voice: str = "Tingting",
    sample_rate: int = 16_000,
    pad_silence_s: float = 0.35,
) -> tuple[Path, float]:
    """Synthesize a deterministic offline 16kHz mono WAV using macOS `say` + `afconvert`.

    Never opens any microphone. Falls back to a deterministic low-amplitude PCM
    test waveform if `say`/`afconvert` are unavailable.
    """
    if shutil.which("say") and shutil.which("afconvert"):
        aiff = out_wav.with_suffix(".aiff")
        raw_wav = out_wav.with_suffix(".raw.wav")
        cmd = ["say", "-v", voice, "-r", "200", "-o", str(aiff), "--", text]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if proc.returncode != 0 or not aiff.exists():
            subprocess.run(
                ["say", "-r", "200", "-o", str(aiff), "--", text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        if aiff.exists():
            conv = subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sample_rate}", "-c", "1", str(aiff), str(raw_wav)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            aiff.unlink(missing_ok=True)
            if conv.returncode == 0 and raw_wav.exists():
                pcm, sr, _ = read_wav_pcm16_mono(raw_wav)
                raw_wav.unlink(missing_ok=True)
                pad = b"\x00\x00" * int(sr * pad_silence_s)
                full_pcm = pad + pcm + pad
                write_wav_pcm16_mono(out_wav, full_pcm, sr)
                return out_wav, len(full_pcm) / (2.0 * sr)

    # Deterministic offline fallback (2.0s silence + synthetic speech-band tone)
    import math
    import struct

    n_pad = int(sample_rate * pad_silence_s)
    n_tone = int(sample_rate * 1.3)
    samples = [0] * n_pad
    for i in range(n_tone):
        val = int(6000 * math.sin(2.0 * math.pi * 220.0 * i / sample_rate))
        samples.append(val)
    samples.extend([0] * n_pad)
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    write_wav_pcm16_mono(out_wav, pcm, sample_rate)
    return out_wav, len(samples) / float(sample_rate)


def _run_subprocess_with_peak_rss(cmd: list[str]) -> tuple[int, float | None]:
    """Run a subprocess and return (returncode, child_peak_rss_mb) via os.wait4."""
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if hasattr(os, "wait4"):
        _, status, rusage = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        proc.returncode = rc
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return rc, round(rusage.ru_maxrss / divisor, 2)
    return proc.wait(), None


def bench_macos_say_tts(
    label: str,
    text: str,
    *,
    voice: str = "Tingting",
    sample_rate: int = 24_000,
    runs: int = 3,
) -> StageResult:
    """Measure zero-download macOS `say` + `afconvert` TTS first-audio latency and child peak RSS."""
    if not (shutil.which("say") and shutil.which("afconvert")):
        return StageResult(stage=f"tts:{label}", backend="macos-say", status="skipped", detail="say/afconvert unavailable")

    latencies_ms: list[float] = []
    durations_s: list[float] = []
    child_peaks_mb: list[float] = []
    with tempfile.TemporaryDirectory(prefix="ova_bench_say_") as tmpdir:
        tmp = Path(tmpdir)
        for i in range(max(1, runs)):
            aiff = tmp / f"out_{i}.aiff"
            wav = tmp / f"out_{i}.wav"
            t0 = time.perf_counter()
            rc1, rss1 = _run_subprocess_with_peak_rss(["say", "-v", voice, "-r", "210", "-o", str(aiff), "--", text])
            if rc1 != 0 or not aiff.exists():
                _, rss1 = _run_subprocess_with_peak_rss(["say", "-r", "210", "-o", str(aiff), "--", text])
            _, rss2 = _run_subprocess_with_peak_rss(
                ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sample_rate}", "-c", "1", str(aiff), str(wav)]
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if wav.exists():
                _, _, dur_s = read_wav_pcm16_mono(wav)
                if dur_s > 0:
                    latencies_ms.append(elapsed_ms)
                    durations_s.append(dur_s)
                    peaks = [p for p in (rss1, rss2) if p is not None]
                    if peaks:
                        child_peaks_mb.append(max(peaks))

    if not latencies_ms:
        return StageResult(
            stage=f"tts:{label}",
            backend=f"macos-say ({voice})",
            status="skipped",
            detail="macos say produced no audio in current session (headless/sandbox speechd restricted)",
        )

    med_ms = round(statistics.median(latencies_ms), 2)
    med_dur = statistics.median(durations_s) if durations_s else 0.0
    rtf = round((med_ms / 1000.0) / med_dur, 4) if med_dur > 0 else None
    child_peak = round(max(child_peaks_mb), 2) if child_peaks_mb else None
    return StageResult(
        stage=f"tts:{label}",
        backend=f"macos-say ({voice})",
        status="ok",
        load_ms=0.0,
        first_output_ms=med_ms,
        total_ms=med_ms,
        rtf=rtf,
        rss_before_mb=None,
        rss_after_mb=None,
        peak_rss_mb=child_peak,
        detail=f"runs={runs}, audio={med_dur:.2f}s, chars={len(text)}, child_peak_rss={child_peak}MiB",
    )


def bench_silero_vad(models_dir: Path | None, wav_path: Path) -> StageResult:
    """Measure Silero VAD ONNX frame processing latency and RSS on an offline WAV."""
    if not (_has_module("onnxruntime") and _has_module("numpy")):
        return StageResult(
            stage="vad",
            backend="silero-vad-onnx",
            status="skipped",
            detail="onnxruntime/numpy not installed in current Python",
        )
    if models_dir is None or not (models_dir / "silero_vad.onnx").exists():
        return StageResult(
            stage="vad",
            backend="silero-vad-onnx",
            status="skipped",
            detail="silero_vad.onnx not found in models_dir",
        )

    import numpy as np
    import onnxruntime as ort

    rss_before = current_rss_mb()
    t_load0 = time.perf_counter()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(models_dir / "silero_vad.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    pcm, sr, dur_s = read_wav_pcm16_mono(wav_path)
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    frame_size = 512 if sr == 16_000 else 256
    context_size = 64 if sr == 16_000 else 32
    input_names = {i.name for i in sess.get_inputs()}
    is_v5 = "state" in input_names
    state = np.zeros((2, 1, 128), dtype=np.float32)
    v5_buf = np.zeros((1, context_size + frame_size), dtype=np.float32)
    h = np.zeros((2, 1, 64), dtype=np.float32)
    c = np.zeros((2, 1, 64), dtype=np.float32)
    sr_arr = np.array(sr, dtype=np.int64)

    frame_times_ms: list[float] = []
    speech_frames = 0
    t_all0 = time.perf_counter()
    for offset in range(0, len(audio) - frame_size + 1, frame_size):
        frame = audio[offset : offset + frame_size]
        t_f0 = time.perf_counter()
        if is_v5:
            # Mirror SileroVad._infer_prob: 64-sample context prefix + 512 new samples (576 @ 16 kHz)
            v5_buf[0, :context_size] = v5_buf[0, frame_size:]
            v5_buf[0, context_size:] = frame
            out, state = sess.run(None, {"input": v5_buf, "state": state, "sr": sr_arr})
        else:
            out, h, c = sess.run(None, {"input": frame.reshape(1, frame_size), "h": h, "c": c, "sr": sr_arr})
        frame_times_ms.append((time.perf_counter() - t_f0) * 1000.0)
        if float(np.asarray(out).reshape(-1)[0]) >= 0.5:
            speech_frames += 1

    total_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
    p50_ms = round(statistics.median(frame_times_ms), 3) if frame_times_ms else 0.0
    rtf = round((total_ms / 1000.0) / dur_s, 5) if dur_s > 0 else None
    win_samples = (context_size + frame_size) if is_v5 else frame_size
    return StageResult(
        stage="vad",
        backend="silero-vad-onnx",
        status="ok",
        load_ms=load_ms,
        first_output_ms=p50_ms,
        total_ms=total_ms,
        rtf=rtf,
        rss_before_mb=rss_before,
        rss_after_mb=current_rss_mb(),
        peak_rss_mb=peak_rss_mb(),
        detail=f"frames={len(frame_times_ms)}, speech_frames={speech_frames}, window={win_samples}, p50_frame={p50_ms}ms",
    )


def bench_sherpa_asr(models_dir: Path | None, wav_path: Path, *, num_threads: int = 4) -> StageResult:
    """Measure Sherpa-ONNX streaming x-asr chunk + tail finish latency on an offline WAV."""
    if not (_has_module("sherpa_onnx") and _has_module("numpy")):
        return StageResult(
            stage="asr",
            backend="sherpa-onnx-x-asr",
            status="skipped",
            detail="sherpa_onnx/numpy not installed in current Python",
        )
    asr_dir = (models_dir / "x-asr") if models_dir is not None else None
    if asr_dir is None or not (asr_dir / "encoder.int8.onnx").exists():
        return StageResult(
            stage="asr",
            backend="sherpa-onnx-x-asr",
            status="skipped",
            detail="x-asr model files not found in models_dir",
        )

    import numpy as np
    import sherpa_onnx

    rss_before = current_rss_mb()
    t_load0 = time.perf_counter()
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(asr_dir / "tokens.txt"),
        encoder=str(asr_dir / "encoder.int8.onnx"),
        decoder=str(asr_dir / "decoder.onnx"),
        joiner=str(asr_dir / "joiner.int8.onnx"),
        num_threads=num_threads,
        sample_rate=16_000,
        feature_dim=80,
    )
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    pcm, sr, dur_s = read_wav_pcm16_mono(wav_path)
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    stream = rec.create_stream()
    chunk_samples = int(sr * 0.1)  # 100 ms streaming chunks

    t_all0 = time.perf_counter()
    for offset in range(0, len(audio), chunk_samples):
        stream.accept_waveform(sr, audio[offset : offset + chunk_samples])
        while rec.is_ready(stream):
            rec.decode_stream(stream)

    t_tail0 = time.perf_counter()
    stream.accept_waveform(sr, np.zeros(int(sr * 0.6), dtype=np.float32))
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    transcript = str(rec.get_result(stream)).strip()
    tail_ms = round((time.perf_counter() - t_tail0) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
    rtf = round((total_ms / 1000.0) / dur_s, 4) if dur_s > 0 else None

    return StageResult(
        stage="asr",
        backend=f"sherpa-onnx-x-asr (t={num_threads})",
        status="ok",
        load_ms=load_ms,
        first_output_ms=tail_ms,
        total_ms=total_ms,
        rtf=rtf,
        rss_before_mb=rss_before,
        rss_after_mb=current_rss_mb(),
        peak_rss_mb=peak_rss_mb(),
        detail=f"audio={dur_s:.2f}s, tail_finish={tail_ms}ms, text={transcript[:28]!r}",
    )


def _sanitize_lexicon(lex_path: Path, tok_path: Path) -> Path:
    if not (lex_path.exists() and tok_path.exists()):
        return lex_path
    valid = {parts[0] for line in tok_path.read_text(encoding="utf-8").splitlines() if (parts := line.strip().split())}
    raw = lex_path.read_text(encoding="utf-8").splitlines()
    clean = [line for line in raw if not (len(line.strip().split()) >= 2 and any(t not in valid for t in line.strip().split()[1:]))]
    if len(clean) == len(raw):
        return lex_path
    out = Path(tempfile.gettempdir()) / f"ova_bench_{lex_path.name}"
    out.write_text("\n".join(clean) + "\n", encoding="utf-8")
    return out


def bench_kokoro_tts(models_dir: Path | None, *, num_threads: int = 4) -> list[StageResult]:
    """Measure Kokoro int8 ONNX warm TTFA across 6-char ZH, 12-char ZH, and EN clauses."""
    if not (_has_module("sherpa_onnx") and _has_module("numpy")):
        return [
            StageResult(
                stage="tts:kokoro",
                backend="kokoro-int8-onnx",
                status="skipped",
                detail="sherpa_onnx/numpy not installed in current Python",
            )
        ]
    kdir = (models_dir / "kokoro") if models_dir is not None else None
    if kdir is None or not (kdir / "model.int8.onnx").exists():
        return [
            StageResult(
                stage="tts:kokoro",
                backend="kokoro-int8-onnx",
                status="skipped",
                detail="kokoro model files not found in models_dir",
            )
        ]

    import sherpa_onnx

    rss_before = current_rss_mb()
    t_load0 = time.perf_counter()
    tok = kdir / "tokens.txt"
    lex = ",".join(
        str(_sanitize_lexicon(p, tok))
        for p in (kdir / "lexicon-us-en.txt", kdir / "lexicon-zh.txt")
        if p.exists()
    )
    engine = sherpa_onnx.OfflineTts(
        sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(kdir / "model.int8.onnx"),
                    voices=str(kdir / "voices.bin"),
                    tokens=str(tok),
                    data_dir=str(kdir / "espeak-ng-data"),
                    dict_dir=str(kdir / "dict"),
                    lexicon=lex,
                ),
                num_threads=num_threads,
            )
        )
    )
    engine.generate("你好，我在。", sid=45, speed=1.05)
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    sr = int(getattr(engine, "sample_rate", 24_000))

    cases = [
        ("kokoro_zh_6c", DEFAULT_ZH_FIRST_CLAUSE_SHORT, 45),
        ("kokoro_zh_12c", DEFAULT_ZH_FIRST_CLAUSE_LONG, 45),
        ("kokoro_en", DEFAULT_EN_FIRST_CLAUSE, 0),
    ]
    results: list[StageResult] = []
    for label, text, sid in cases:
        r_before = current_rss_mb()
        t0 = time.perf_counter()
        audio = engine.generate(text, sid=sid, speed=1.05)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        dur_s = len(audio.samples) / float(sr) if sr > 0 else 0.0
        rtf = round((elapsed_ms / 1000.0) / dur_s, 4) if dur_s > 0 else None
        results.append(
            StageResult(
                stage=f"tts:{label}",
                backend=f"kokoro-int8-onnx (t={num_threads})",
                status="ok",
                load_ms=load_ms if not results else 0.0,
                first_output_ms=elapsed_ms,
                total_ms=elapsed_ms,
                rtf=rtf,
                rss_before_mb=rss_before if not results else r_before,
                rss_after_mb=current_rss_mb(),
                peak_rss_mb=peak_rss_mb(),
                detail=f"chars={len(text)}, audio={dur_s:.2f}s",
            )
        )
    return results


def bench_ollama_llm(model: str, *, host: str = "127.0.0.1:11434", cjk_first_cap: int = 6) -> StageResult:
    """Measure local Ollama streaming TTFT and time-to-first-clause."""
    payload = json.dumps(
        {
            "model": model,
            "stream": True,
            "messages": [
                {"role": "system", "content": "你是简洁的语音助手，每次用中文回复一两句短句。"},
                {"role": "user", "content": DEFAULT_ZH_SAMPLE_TEXT},
            ],
            "options": {"num_predict": 48, "temperature": 0.2},
        }
    ).encode("utf-8")

    rss_before = current_rss_mb()
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    first_clause_ms: float | None = None
    buf = ""
    tokens = 0
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection(host, timeout=20.0)
        conn.request("POST", "/api/chat", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return StageResult(
                stage="llm",
                backend=f"ollama ({model})",
                status="skipped",
                detail=f"local ollama returned HTTP {resp.status}",
            )
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            obj = json.loads(line)
            delta = str(obj.get("message", {}).get("content", ""))
            if delta:
                now_ms = (time.perf_counter() - t0) * 1000.0
                if ttft_ms is None:
                    ttft_ms = round(now_ms, 2)
                buf += delta
                tokens += 1
                cjk_count = sum(1 for ch in buf if "\u4e00" <= ch <= "\u9fff")
                if first_clause_ms is None and (
                    cjk_count >= cjk_first_cap or any(p in buf for p in ("，", "。", "！", "？", ",", "."))
                ):
                    first_clause_ms = round(now_ms, 2)
            if obj.get("done"):
                break
    except (http.client.HTTPException, OSError, TimeoutError, ValueError) as exc:
        return StageResult(
            stage="llm",
            backend=f"ollama ({model})",
            status="skipped",
            detail=f"local ollama unreachable: {exc}",
        )
    finally:
        if conn is not None:
            conn.close()

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return StageResult(
        stage="llm",
        backend=f"ollama ({model})",
        status="ok",
        load_ms=0.0,
        first_output_ms=first_clause_ms or ttft_ms,
        total_ms=total_ms,
        rss_before_mb=rss_before,
        rss_after_mb=current_rss_mb(),
        peak_rss_mb=peak_rss_mb(),
        detail=f"ttft={ttft_ms}ms, first_clause(cjk<={cjk_first_cap})={first_clause_ms}ms, chunks={tokens}",
    )


def format_markdown_report(
    hardware: dict[str, Any],
    runtimes: dict[str, bool],
    results: list[StageResult],
) -> str:
    """Render benchmark results as a concise Markdown table."""
    lines = [
        "# Apple Silicon Offline Voice Stack Benchmark",
        "",
        f"- Hardware: `{hardware['chip']}` ({hardware['memory_gb']} GB RAM, {hardware['cpu_count']} cores, Python {hardware['python']})",
        "- Microphone: **disabled** (offline local WAV replay only)",
        "- Detected runtimes: " + ", ".join(f"`{k}`={'yes' if v else 'no'}" for k, v in runtimes.items()),
        "",
        "| Stage | Backend | Status | Load (ms) | First Output (ms) | Total (ms) | RTF | Peak RSS (MiB) | Detail |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        def _fmt(v: float | None) -> str:
            return "" if v is None else f"{v}"

        lines.append(
            f"| {r.stage} | {r.backend} | {r.status} | {_fmt(r.load_ms)} | {_fmt(r.first_output_ms)} "
            f"| {_fmt(r.total_ms)} | {_fmt(r.rtf)} | {_fmt(r.peak_rss_mb)} | {r.detail} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline Apple Silicon local voice stack benchmark (no mic).")
    parser.add_argument("--models-dir", default="", help="Path to .models directory")
    parser.add_argument("--sample-zh", default="", help="Optional path to 16kHz mono Chinese WAV sample")
    parser.add_argument("--threads", type=int, default=4, help="ONNX thread count (default: 4)")
    parser.add_argument("--say-runs", type=int, default=3, help="Iterations for macOS Say baseline (default: 3)")
    parser.add_argument("--include-ollama", action="store_true", help="Also probe local Ollama chat latency")
    parser.add_argument("--ollama-model", default="qwen3:4b-instruct", help="Ollama model name")
    parser.add_argument("--include-mlx", action="store_true", help="Also benchmark Apple Silicon mlx-audio TTS")
    parser.add_argument(
        "--mlx-tts-model",
        default="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit",
        help="Hugging Face repo or local path for mlx-audio TTS",
    )
    parser.add_argument("--mlx-tts-voice", default="Vivian", help="Speaker name for mlx-audio CustomVoice models")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON benchmark report")
    return parser.parse_args(argv)


def bench_mlx_tts(
    model_id: str = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit",
    *,
    voice: str = "Vivian",
) -> list[StageResult]:
    """Measure mlx-audio TTS load, warm-up, first streaming chunk latency, total latency, and Peak RSS."""
    if not (_has_module("mlx_audio") and _has_module("numpy")):
        return [
            StageResult(
                stage="tts:mlx",
                backend=f"mlx-audio ({model_id.split('/')[-1]})",
                status="skipped",
                detail="mlx_audio/numpy not installed in current Python",
            )
        ]

    import inspect

    import numpy as np
    from mlx_audio.tts.utils import load_model

    rss_before = current_rss_mb()
    t_load0 = time.perf_counter()
    model = load_model(model_id)
    params = inspect.signature(model.generate).parameters
    warm_kw: dict[str, Any] = {}
    if "voice" in params and voice:
        warm_kw["voice"] = voice
    if "verbose" in params:
        warm_kw["verbose"] = False
    if "stream" in params:
        warm_kw["stream"] = False
    for _ in model.generate("好", **warm_kw):
        pass
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    cases = [
        ("mlx_zh_6c", DEFAULT_ZH_FIRST_CLAUSE_SHORT),
        ("mlx_zh_12c", DEFAULT_ZH_FIRST_CLAUSE_LONG),
        ("mlx_en", DEFAULT_EN_FIRST_CLAUSE),
    ]
    results: list[StageResult] = []
    short_name = model_id.split("/")[-1]
    for label, text in cases:
        r_before = current_rss_mb()
        gen_kw: dict[str, Any] = {}
        if "voice" in params and voice:
            gen_kw["voice"] = voice
        if "verbose" in params:
            gen_kw["verbose"] = False
        if "stream" in params:
            gen_kw["stream"] = True
            if "streaming_interval" in params:
                gen_kw["streaming_interval"] = 0.45

        t0 = time.perf_counter()
        first_chunk_ms: float | None = None
        total_samples = 0
        sr = int(getattr(model, "sample_rate", 24_000))
        chunks = 0
        for item in model.generate(text, **gen_kw):
            arr = np.asarray(getattr(item, "audio", item), dtype=np.float32).reshape(-1)
            sr = int(getattr(item, "sample_rate", sr) or sr)
            if arr.size > 0:
                chunks += 1
                total_samples += arr.size
                if first_chunk_ms is None:
                    first_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        dur_s = total_samples / float(sr) if sr > 0 else 0.0
        rtf = round((total_ms / 1000.0) / dur_s, 4) if dur_s > 0 else None
        results.append(
            StageResult(
                stage=f"tts:{label}",
                backend=f"mlx-audio ({short_name})",
                status="ok",
                load_ms=load_ms if not results else 0.0,
                first_output_ms=first_chunk_ms or total_ms,
                total_ms=total_ms,
                rtf=rtf,
                rss_before_mb=rss_before if not results else r_before,
                rss_after_mb=current_rss_mb(),
                peak_rss_mb=peak_rss_mb(),
                detail=f"chars={len(text)}, audio={dur_s:.2f}s, chunks={chunks}, sr={sr}",
            )
        )
    return results


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    hardware = detect_hardware_summary()
    runtimes = detect_runtimes()
    models_dir = discover_models_dir(args.models_dir)
    results: list[StageResult] = []

    with tempfile.TemporaryDirectory(prefix="ova_offline_wav_") as tmpdir:
        if args.sample_zh:
            zh_wav = Path(args.sample_zh).expanduser()
        else:
            zh_wav, _ = generate_offline_wav_sample(DEFAULT_ZH_SAMPLE_TEXT, Path(tmpdir) / "sample_zh.wav", voice="Tingting")

        results.append(bench_silero_vad(models_dir, zh_wav))
        results.append(bench_sherpa_asr(models_dir, zh_wav, num_threads=args.threads))
        results.extend(bench_kokoro_tts(models_dir, num_threads=args.threads))
        results.append(bench_macos_say_tts("say_zh_6c", DEFAULT_ZH_FIRST_CLAUSE_SHORT, voice="Tingting", runs=args.say_runs))
        results.append(bench_macos_say_tts("say_zh_12c", DEFAULT_ZH_FIRST_CLAUSE_LONG, voice="Tingting", runs=args.say_runs))
        results.append(bench_macos_say_tts("say_en", DEFAULT_EN_FIRST_CLAUSE, voice="Samantha", runs=args.say_runs))

        if args.include_mlx:
            results.extend(bench_mlx_tts(args.mlx_tts_model, voice=args.mlx_tts_voice))

        if args.include_ollama:
            results.append(bench_ollama_llm(args.ollama_model))

    payload = {
        "hardware": hardware,
        "runtimes": runtimes,
        "models_dir": str(models_dir) if models_dir else "",
        "results": [r.to_dict() for r in results],
    }
    if args.json_out:
        out_path = Path(args.json_out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(format_markdown_report(hardware, runtimes, results))
    return payload


def main(argv: list[str] | None = None) -> int:
    run_benchmark(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
