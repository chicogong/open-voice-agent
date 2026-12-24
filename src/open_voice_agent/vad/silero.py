"""Stateful Silero VAD v6 ONNX adapter without a Torch dependency."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, cast

from open_voice_agent.vad.frame import PCM_SAMPLE_RATE, PCM_SAMPLES_PER_FRAME, PcmFrame

_SESSION_CACHE: dict[tuple[int, str], Any] = {}
_SESSION_CACHE_LOCK = threading.Lock()


def _create_onnx_session(ort: Any, model_path: Path) -> Any:
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _get_or_create_session(ort: Any, model_path: Path, *, use_session_cache: bool = True) -> Any:
    if not use_session_cache:
        return _create_onnx_session(ort, model_path)
    cache_key = (id(ort.InferenceSession), str(model_path.resolve()))
    with _SESSION_CACHE_LOCK:
        cached = _SESSION_CACHE.get(cache_key)
        if cached is not None:
            return cached
        session = _create_onnx_session(ort, model_path)
        _SESSION_CACHE[cache_key] = session
        return session


def preload_silero_session(model_path: Path) -> Any:
    """Preload and cache the Silero ONNX InferenceSession at process startup."""
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError("install the 'vad' extra to use SileroVadOnnx") from error
    return _get_or_create_session(ort, model_path, use_session_cache=True)


def clear_silero_session_cache() -> None:
    """Clear the process-level Silero ONNX InferenceSession cache."""
    with _SESSION_CACHE_LOCK:
        _SESSION_CACHE.clear()


class SileroVadOnnx:
    """Run the pinned Silero model one canonical PCM frame at a time."""

    def __init__(self, model_path: Path, *, use_session_cache: bool = True) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("install the 'vad' extra to use SileroVadOnnx") from error

        self._session: Any = _get_or_create_session(ort, model_path, use_session_cache=use_session_cache)
        self._np: Any = np
        self._sr: Any = np.array(PCM_SAMPLE_RATE, dtype=np.int64)
        self._state: Any
        self._context: Any
        self.reset()

    def reset(self) -> None:
        self._state = self._np.zeros((2, 1, 128), dtype=self._np.float32)
        self._context = self._np.zeros((1, 64), dtype=self._np.float32)

    def probability(self, frame: PcmFrame) -> float:
        samples = self._np.frombuffer(frame.data, dtype="<i2").astype(self._np.float32)
        if samples.shape != (PCM_SAMPLES_PER_FRAME,):
            raise ValueError(f"expected {PCM_SAMPLES_PER_FRAME} PCM samples")
        samples = samples.reshape(1, -1) / 32768.0
        model_input = self._np.concatenate((self._context, samples), axis=1)
        output, self._state = self._session.run(
            None,
            {
                "input": model_input,
                "state": self._state,
                "sr": self._sr,
            },
        )
        self._context = model_input[:, -64:]
        probability = float(cast(Any, output).reshape(-1)[0])
        if not 0.0 <= probability <= 1.0:
            raise RuntimeError(f"model returned invalid probability: {probability}")
        return probability
