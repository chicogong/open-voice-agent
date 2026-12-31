"""Pluggable local ASR/TTS backends: Sherpa-ONNX x-asr, Kokoro int8, MLX-Audio, and macOS Say."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import inspect
import os
import shutil
import tempfile
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

from .asr import StreamingAsr
from .config import VoiceConfig
from .llm import StreamingLlm
from .tts import StreamingTts

PartialCallback = Callable[[str], Awaitable[None]]

KOKORO_VOICE_MAP: dict[str, int] = {"": 45, "kokoro_zh_f1": 45, "kokoro_zh_f2": 46, "kokoro_zh_m1": 49, "kokoro_en_f1": 0}
LOCAL_VOICE_PRESETS: list[dict[str, str]] = [
    {"id": "kokoro_zh_f1", "label": "Kokoro 中文女声 1"},
    {"id": "kokoro_zh_f2", "label": "Kokoro 中文女声 2"},
    {"id": "kokoro_zh_m1", "label": "Kokoro 中文男声"},
    {"id": "kokoro_en_f1", "label": "Kokoro English"},
    {"id": "Vivian", "label": "MLX Qwen3 Vivian"},
]


def discover_models_dir(explicit_dir: str = "") -> Path | None:
    roots = [
        *(Path(d).expanduser() for d in (explicit_dir, os.getenv("OVA_MODELS_DIR") or "") if d),
        Path.cwd() / ".models",
        Path(__file__).resolve().parents[2] / ".models",
        Path.home() / ".cache" / "open-voice-agent" / "models",
        Path.home() / ".open-voice-agent" / "models",
    ]
    return next((p for p in roots if p.is_dir()), None)


def inspect_local_models(explicit_dir: str = "") -> dict[str, Any]:
    root = discover_models_dir(explicit_dir)
    if root is None:
        return {"models_dir": "", "silero_vad": False, "x_asr": False, "kokoro": False}
    return {
        "models_dir": str(root),
        "silero_vad": (root / "silero_vad.onnx").exists(),
        "x_asr": (root / "x-asr" / "encoder.int8.onnx").exists() and (root / "x-asr" / "tokens.txt").exists(),
        "kokoro": (root / "kokoro" / "model.int8.onnx").exists() and (root / "kokoro" / "voices.bin").exists(),
    }


def _strip_wav_header(data: bytes) -> bytes:
    if len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        idx = data.find(b"data")
        return data[idx + 8 :] if idx != -1 and idx + 8 <= len(data) else data[44:]
    return data


async def _run_subproc(cmd: list[str]) -> int:
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    try:
        return await proc.wait()
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        raise


def default_onnx_threads() -> int:
    """Pick P-core-friendly ONNX thread count (2..6) to avoid E-core oversubscription."""
    return min(6, max(2, (os.cpu_count() or 4) // 2))


_ASR_CACHE_LOCK = threading.Lock()
_ASR_ENGINE_CACHE: dict[tuple[str, int], Any] = {}


def clear_asr_cache() -> None:
    """Clear process-wide Sherpa-ONNX ASR recognizer cache (primarily for tests)."""
    with _ASR_CACHE_LOCK:
        _ASR_ENGINE_CACHE.clear()


class LocalSherpaAsr:
    """Offline streaming transducer ASR using a shared process-wide Sherpa-ONNX x-asr recognizer."""

    def __init__(self, model_dir: Path, *, on_partial: PartialCallback | None = None, num_threads: int | None = None) -> None:
        self._model_dir = model_dir
        self._on_partial = on_partial
        self._num_threads = num_threads if num_threads is not None else default_onnx_threads()
        self._rec: Any = None
        self._stream: Any = None
        self._last = ""
        self._lock = threading.Lock()

    def _cache_key(self) -> tuple[str, int]:
        return (str(self._model_dir.resolve()), self._num_threads)

    def _ensure(self) -> Any:
        if self._rec is None:
            key = self._cache_key()
            with _ASR_CACHE_LOCK:
                rec = _ASR_ENGINE_CACHE.get(key)
                if rec is None:
                    import sherpa_onnx

                    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                        tokens=str(self._model_dir / "tokens.txt"),
                        encoder=str(self._model_dir / "encoder.int8.onnx"),
                        decoder=str(self._model_dir / "decoder.onnx"),
                        joiner=str(self._model_dir / "joiner.int8.onnx"),
                        num_threads=self._num_threads, sample_rate=16_000, feature_dim=80,
                    )
                    _ASR_ENGINE_CACHE[key] = rec
                self._rec = rec
        if self._stream is None:
            self._stream = self._rec.create_stream()
        return self._rec

    def _warmup_sync(self) -> None:
        with self._lock:
            self._ensure()

    async def warmup(self) -> None:
        await asyncio.to_thread(self._warmup_sync)

    def _decode_sync(self, pcm_16k: bytes) -> str:
        with self._lock:
            rec = self._ensure()
            self._stream.accept_waveform(16_000, np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32) / 32768.0)
            while rec.is_ready(self._stream):
                rec.decode_stream(self._stream)
            return str(rec.get_result(self._stream)).strip()

    async def send_audio(self, pcm_16k: bytes) -> None:
        if not pcm_16k:
            return
        text = await asyncio.to_thread(self._decode_sync, pcm_16k)
        if text and text != self._last:
            self._last = text
            if self._on_partial is not None:
                await self._on_partial(text)

    def _finish_sync(self) -> str:
        with self._lock:
            if self._rec is None or self._stream is None:
                return self._last
            # 0.6s right-context silence tail prevents clipping the final transducer syllable.
            self._stream.accept_waveform(16_000, np.zeros(9600, dtype=np.float32))
            self._stream.input_finished()
            while self._rec.is_ready(self._stream):
                self._rec.decode_stream(self._stream)
            return str(self._rec.get_result(self._stream)).strip() or self._last

    async def finish(self) -> str:
        return await asyncio.to_thread(self._finish_sync)

    async def reset(self) -> None:
        with self._lock:
            self._last = ""
            self._stream = self._rec.create_stream() if self._rec is not None else None

    async def close(self) -> None:
        with self._lock:
            self._stream, self._last = None, ""


_KOKORO_CACHE_LOCK = threading.Lock()
_KOKORO_ENGINE_CACHE: dict[tuple[str, int], tuple[Any, threading.Lock, int]] = {}
_KOKORO_WARMED_KEYS: set[tuple[str, int]] = set()


def clear_kokoro_cache() -> None:
    """Clear process-wide Kokoro ONNX engine cache (primarily for tests)."""
    with _KOKORO_CACHE_LOCK:
        _KOKORO_ENGINE_CACHE.clear()
        _KOKORO_WARMED_KEYS.clear()


def sanitize_kokoro_lexicon(lexicon_path: Path, tokens_path: Path) -> Path:
    """Filter out lexicon entries referencing unknown tokens (e.g. '呣 ❓' in kokoro-v1.1-zh)."""
    if not lexicon_path.exists() or not tokens_path.exists():
        return lexicon_path
    try:
        valid_tokens = {
            parts[0]
            for line in tokens_path.read_text(encoding="utf-8").splitlines()
            if (parts := line.strip().split())
        }
        if not valid_tokens:
            return lexicon_path
        st = lexicon_path.stat()
        key = f"{lexicon_path.resolve()}:{st.st_size}:{st.st_mtime_ns}:{tokens_path.stat().st_size}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
        cached = Path(tempfile.gettempdir()) / f"ova_kokoro_{digest}_{lexicon_path.name}"
        if cached.exists():
            return cached
        raw_lines = lexicon_path.read_text(encoding="utf-8").splitlines()
        clean_lines: list[str] = []
        removed = 0
        for line in raw_lines:
            parts = line.strip().split()
            if len(parts) >= 2 and any(tok not in valid_tokens for tok in parts[1:]):
                removed += 1
                continue
            clean_lines.append(line)
        if removed == 0:
            return lexicon_path
        tmp = cached.with_suffix(".tmp")
        tmp.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
        os.replace(tmp, cached)
        return cached
    except OSError:
        return lexicon_path


class LocalKokoroTts:
    """Offline 24 kHz multi-lingual TTS using a shared process-wide Sherpa-ONNX Kokoro int8 engine."""

    def __init__(self, model_dir: Path, *, voice: str = "kokoro_zh_f1", speed: float = 1.05, num_threads: int | None = None) -> None:
        self._model_dir = model_dir
        self._voice = voice or "kokoro_zh_f1"
        self._speed = speed
        self._num_threads = num_threads if num_threads is not None else default_onnx_threads()
        self.sample_rate = 24_000
        self._engine: Any = None
        self._warmed = False
        self._lock = threading.Lock()

    def _cache_key(self) -> tuple[str, int]:
        return (str(self._model_dir.resolve()), self._num_threads)

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        v = voice.strip()
        self._voice = v if v in KOKORO_VOICE_MAP else "kokoro_zh_f1"

    def _ensure(self) -> Any:
        if self._engine is not None:
            return self._engine
        key = self._cache_key()
        with _KOKORO_CACHE_LOCK:
            cached = _KOKORO_ENGINE_CACHE.get(key)
            if cached is not None:
                self._engine, self._lock, self.sample_rate = cached
                self._warmed = key in _KOKORO_WARMED_KEYS
                return self._engine

            import sherpa_onnx

            m = self._model_dir
            tokens_file = m / "tokens.txt"
            lex = ",".join(
                str(sanitize_kokoro_lexicon(p, tokens_file))
                for p in (m / "lexicon-us-en.txt", m / "lexicon-zh.txt")
                if p.exists()
            )
            engine = sherpa_onnx.OfflineTts(
                sherpa_onnx.OfflineTtsConfig(
                    model=sherpa_onnx.OfflineTtsModelConfig(
                        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                            model=str(m / "model.int8.onnx"), voices=str(m / "voices.bin"),
                            tokens=str(m / "tokens.txt"), data_dir=str(m / "espeak-ng-data"),
                            dict_dir=str(m / "dict"), lexicon=lex,
                        ),
                        num_threads=self._num_threads,
                    )
                )
            )
            sr = int(getattr(engine, "sample_rate", 24_000))
            lock = threading.Lock()
            _KOKORO_ENGINE_CACHE[key] = (engine, lock, sr)
            self._engine, self._lock, self.sample_rate = engine, lock, sr
            return self._engine

    def _warmup_sync(self) -> None:
        key = self._cache_key()
        if self._warmed or key in _KOKORO_WARMED_KEYS:
            self._ensure()
            self._warmed = True
            return
        engine = self._ensure()
        with self._lock:
            if key not in _KOKORO_WARMED_KEYS:
                with contextlib.suppress(Exception):
                    engine.generate("你好，我在。", sid=KOKORO_VOICE_MAP.get(self._voice, 45), speed=self._speed)
                with _KOKORO_CACHE_LOCK:
                    _KOKORO_WARMED_KEYS.add(key)
            self._warmed = True

    async def warmup(self) -> None:
        await asyncio.to_thread(self._warmup_sync)

    def _synth_sync(self, text: str) -> bytes:
        engine = self._ensure()
        with self._lock:
            audio = engine.generate(text, sid=KOKORO_VOICE_MAP.get(self._voice, 45), speed=self._speed)
        return np.clip(np.asarray(audio.samples, dtype=np.float32) * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()

    async def synthesize_stream(self, task_id: str, text_chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        del task_id
        async for clause in text_chunks:
            text = clause.strip()
            if not text:
                continue
            pcm = await asyncio.to_thread(self._synth_sync, text)
            for i in range(0, len(pcm), 4800):
                yield pcm[i : i + 4800]

    async def close(self) -> None:
        return None


_MLX_TTS_CACHE_LOCK = threading.Lock()
_MLX_TTS_ENGINE_CACHE: dict[str, tuple[Any, threading.Lock]] = {}
_MLX_WARMED_MODELS: set[str] = set()


def clear_mlx_cache() -> None:
    """Clear process-wide MLX-Audio TTS model cache (primarily for tests)."""
    with _MLX_TTS_CACHE_LOCK:
        _MLX_TTS_ENGINE_CACHE.clear()
        _MLX_WARMED_MODELS.clear()


def _normalize_mlx_voice(voice: str) -> str:
    v = voice.strip()
    if not v or v.startswith("kokoro_"):
        return "Vivian"
    if v == "zh_ref_studio_vivian":
        return "Vivian"
    return v


def _resample_float32_mono(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_sr <= 0 or src_sr == dst_sr:
        return arr
    if importlib.util.find_spec("soxr") is not None:
        import soxr

        return np.asarray(soxr.resample(arr, src_sr, dst_sr, quality="MQ"), dtype=np.float32)
    out_len = max(1, round(arr.size * dst_sr / float(src_sr)))
    x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
    return np.asarray(np.interp(x_new, x_old, arr), dtype=np.float32)


class LocalMlxTts:
    """Apple Silicon local MLX TTS supporting streaming Qwen3-TTS / VoxCPM2 via mlx-audio."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit",
        *,
        voice: str = "Vivian",
        speed: float = 1.0,
        sample_rate: int = 24_000,
        ref_audio: str = "",
        ref_text: str = "",
    ) -> None:
        self._model_id = model_id.strip() or "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
        self._voice = _normalize_mlx_voice(voice)
        self._speed = max(0.5, min(2.0, float(speed)))
        self.sample_rate = sample_rate
        self._ref_audio = ref_audio.strip()
        self._ref_text = ref_text.strip()
        self._model: Any = None
        self._lock = threading.Lock()
        self._warmed = False

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        self._voice = _normalize_mlx_voice(voice)

    def _ensure(self) -> Any:
        if self._model is not None:
            return self._model
        with _MLX_TTS_CACHE_LOCK:
            cached = _MLX_TTS_ENGINE_CACHE.get(self._model_id)
            if cached is not None:
                self._model, self._lock = cached
                self._warmed = self._model_id in _MLX_WARMED_MODELS
                return self._model

            from mlx_audio.tts.utils import load_model

            model = load_model(self._model_id)
            lock = threading.Lock()
            _MLX_TTS_ENGINE_CACHE[self._model_id] = (model, lock)
            self._model, self._lock = model, lock
            return self._model

    def _build_gen_kwargs(self, model: Any, *, stream: bool = True) -> dict[str, Any]:
        sig = inspect.signature(model.generate)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        ref_path = Path(self._ref_audio).expanduser() if self._ref_audio else None
        if ref_path is not None and ref_path.exists() and "ref_audio" in params:
            kwargs["ref_audio"] = str(ref_path)
            if self._ref_text and "ref_text" in params:
                kwargs["ref_text"] = self._ref_text
        elif "voice" in params and self._voice:
            kwargs["voice"] = self._voice
        if "speed" in params:
            kwargs["speed"] = self._speed
        if "verbose" in params:
            kwargs["verbose"] = False
        if stream and "stream" in params:
            kwargs["stream"] = True
            if "streaming_interval" in params:
                kwargs["streaming_interval"] = 0.45
        return kwargs

    def _result_to_pcm16(self, model: Any, res: Any) -> bytes:
        audio = getattr(res, "audio", res)
        if audio is None:
            return b""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return b""
        src_sr = int(getattr(res, "sample_rate", 0) or getattr(model, "sample_rate", self.sample_rate))
        if src_sr != self.sample_rate:
            arr = _resample_float32_mono(arr, src_sr, self.sample_rate)
        pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()
        return pcm[: len(pcm) - (len(pcm) % 2)]

    def _warmup_sync(self) -> None:
        if self._warmed or self._model_id in _MLX_WARMED_MODELS:
            self._ensure()
            self._warmed = True
            return
        model = self._ensure()
        with self._lock:
            if self._model_id not in _MLX_WARMED_MODELS:
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    gen = model.generate("好", **self._build_gen_kwargs(model, stream=False))
                    if hasattr(gen, "__iter__"):
                        for _ in gen:
                            pass
                with _MLX_TTS_CACHE_LOCK:
                    _MLX_WARMED_MODELS.add(self._model_id)
            self._warmed = True

    async def warmup(self) -> None:
        await asyncio.to_thread(self._warmup_sync)

    async def _stream_clause(self, text: str) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
        stop = threading.Event()

        def _enqueue(val: bytes | BaseException | None) -> None:
            with contextlib.suppress(RuntimeError):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(q.put_nowait, val)

        def _worker() -> None:
            try:
                if stop.is_set():
                    return
                model = self._ensure()
                kwargs = self._build_gen_kwargs(model, stream=True)
                with self._lock:
                    if stop.is_set():
                        return
                    gen = model.generate(text, **kwargs)
                    results = gen if hasattr(gen, "__iter__") else [gen]
                    try:
                        for item in results:
                            if stop.is_set():
                                break
                            pcm = self._result_to_pcm16(model, item)
                            if pcm and not stop.is_set():
                                _enqueue(pcm)
                    finally:
                        close_fn = getattr(gen, "close", None)
                        if callable(close_fn):
                            with contextlib.suppress(Exception):
                                close_fn()
            except (OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
                if not stop.is_set():
                    _enqueue(exc)
            finally:
                _enqueue(None)

        fut = asyncio.to_thread(_worker)
        worker_task = asyncio.ensure_future(fut)
        completed = False
        try:
            while True:
                item = await q.get()
                if item is None:
                    completed = True
                    break
                if isinstance(item, BaseException):
                    completed = True
                    raise item
                for i in range(0, len(item), 4800):
                    yield item[i : i + 4800]
        finally:
            stop.set()
            if completed or worker_task.done():
                with contextlib.suppress(asyncio.CancelledError, OSError, RuntimeError, ValueError, TypeError, ImportError):
                    await worker_task
            else:
                # Detach in-flight worker so barge-in / interrupt returns immediately;
                # self._lock serializes any subsequent MLX inference safely.
                worker_task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

    async def synthesize_stream(self, task_id: str, text_chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        del task_id
        async for clause in text_chunks:
            text = clause.strip()
            if not text:
                continue
            async for frame in self._stream_clause(text):
                yield frame

    async def close(self) -> None:
        return None


class MacOsSayTts:
    """Zero-download local TTS on macOS using native `say` + `afconvert` -> 24 kHz PCM16LE."""

    def __init__(self, *, voice: str = "Tingting", rate_wpm: int = 210, sample_rate: int = 24_000) -> None:
        self._voice, self._rate_wpm, self.sample_rate = voice or "Tingting", rate_wpm, sample_rate

    @property
    def voice(self) -> str:
        return self._voice

    def set_voice(self, voice: str) -> None:
        v = voice.strip()
        self._voice = "Tingting" if not v or v.startswith(("zh_ref_", "kokoro_")) else v

    async def warmup(self) -> None:
        return None

    async def _synth_clause(self, text: str) -> bytes:
        if not shutil.which("say") or not shutil.which("afconvert"):
            raise RuntimeError("macOS native `say`/`afconvert` unavailable")
        with tempfile.TemporaryDirectory(prefix="ova_say_") as tmpdir:
            aiff, wav = Path(tmpdir) / "out.aiff", Path(tmpdir) / "out.wav"
            cmd = ["say", "-r", str(self._rate_wpm), "-o", str(aiff), "--", text]
            if self._voice and self._voice.lower() != "default":
                cmd[1:1] = ["-v", self._voice]
            rc = await _run_subproc(cmd)
            if (rc != 0 or not aiff.exists()) and "-v" in cmd:
                rc = await _run_subproc(["say", "-r", str(self._rate_wpm), "-o", str(aiff), "--", text])
            if rc != 0 or not aiff.exists():
                return b""
            if await _run_subproc(["afconvert", "-f", "WAVE", "-d", f"LEI16@{self.sample_rate}", "-c", "1", str(aiff), str(wav)]) != 0 or not wav.exists():
                return b""
            pcm = _strip_wav_header(wav.read_bytes())
            return pcm[: len(pcm) - (len(pcm) % 2)]

    async def synthesize_stream(self, task_id: str, text_chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        del task_id
        async for clause in text_chunks:
            text = clause.strip()
            if not text:
                continue
            pcm = await self._synth_clause(text)
            for i in range(0, len(pcm), 4800):
                yield pcm[i : i + 4800]

    async def close(self) -> None:
        return None


OLLAMA_MODEL_PREFERENCES: tuple[str, ...] = (
    "qwen3:4b-instruct",
    "qwen3:4b",
    "qwen2.5:7b",
    "qwen2.5:3b",
    "qwen3",
    "qwen2.5",
    "llama3.2",
    "llama3.1",
    "gemma3",
    "gemma2",
)


def pick_ollama_model(preferred: str, installed: list[str]) -> str:
    """Select the best available Ollama chat model, falling back when preferred is not pulled."""
    clean = [m.strip() for m in installed if m and m.strip()]
    if not clean:
        return preferred
    if preferred in clean:
        return preferred
    if f"{preferred}:latest" in clean:
        return f"{preferred}:latest"
    chat_models = [m for m in clean if not any(tok in m.lower() for tok in ("embed", "rerank"))] or clean
    for cand in OLLAMA_MODEL_PREFERENCES:
        if cand in chat_models:
            return cand
    for cand in OLLAMA_MODEL_PREFERENCES:
        for model in chat_models:
            if model.lower().startswith(cand):
                return model
    return chat_models[0]


async def resolve_ollama_model(base_url: str, preferred: str, *, timeout_s: float = 1.5) -> str:
    """Probe Ollama /api/tags and fall back to an installed chat model if preferred is missing."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    tags_url = f"{root}/api/tags"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s)) as session, session.get(tags_url) as resp:
            if resp.status != 200:
                return preferred
            data = await resp.json(content_type=None)
    except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
        return preferred
    raw_models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(raw_models, list):
        return preferred
    names = [str(m.get("name", "")).strip() for m in raw_models if isinstance(m, dict) and m.get("name")]
    return pick_ollama_model(preferred, names)


def build_llm_backend(config: VoiceConfig, *, mode: str) -> StreamingLlm:
    if mode.startswith("local-"):
        return StreamingLlm(
            config.ollama_base_url, config.ollama_model, "ollama",
            temperature=config.llm_temperature, max_tokens=config.llm_max_tokens,
        )
    return StreamingLlm(
        config.llm_base_url, config.llm_model, config.llm_api_key,
        temperature=config.llm_temperature, max_tokens=config.llm_max_tokens,
    )


def build_asr_backend(config: VoiceConfig, *, mode: str, on_partial: PartialCallback | None = None) -> StreamingAsr | LocalSherpaAsr:
    if mode in {"local-onnx", "local-mlx", "hybrid"}:
        models = inspect_local_models(config.models_dir)
        if models["x_asr"]:
            return LocalSherpaAsr(Path(models["models_dir"]) / "x-asr", on_partial=on_partial)
    return StreamingAsr(config.asr_url, finish_timeout_s=config.asr_finish_timeout_s, on_partial=on_partial)


def build_tts_backend(config: VoiceConfig, *, mode: str) -> StreamingTts | LocalKokoroTts | MacOsSayTts | LocalMlxTts:
    if mode == "local-mlx":
        if importlib.util.find_spec("mlx_audio") is not None:
            # Keep MLX synthesis at neutral 1.0x; web/app.js WSOLA applies config.playback_speed
            # dynamically on session start and update_config() without double-scaling.
            return LocalMlxTts(
                config.mlx_tts_model,
                voice=config.tts_voice,
                speed=1.0,
                sample_rate=config.tts_sample_rate,
                ref_audio=config.mlx_ref_audio,
                ref_text=config.mlx_ref_text,
            )
        models = inspect_local_models(config.models_dir)
        if models["kokoro"]:
            return LocalKokoroTts(Path(models["models_dir"]) / "kokoro", voice=config.tts_voice if config.tts_voice in KOKORO_VOICE_MAP else "kokoro_zh_f1")
    if mode == "local-onnx":
        models = inspect_local_models(config.models_dir)
        if models["kokoro"]:
            return LocalKokoroTts(Path(models["models_dir"]) / "kokoro", voice=config.tts_voice if config.tts_voice in KOKORO_VOICE_MAP else "kokoro_zh_f1")
    if mode == "local-lite" and shutil.which("say") and shutil.which("afconvert"):
        v = config.tts_voice if config.tts_voice and not config.tts_voice.startswith(("zh_ref_", "kokoro_")) else "Tingting"
        return MacOsSayTts(voice=v, sample_rate=config.tts_sample_rate)
    return StreamingTts(config.tts_url, voice=config.tts_voice, sample_rate=config.tts_sample_rate)
