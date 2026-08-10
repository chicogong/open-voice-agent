"""Stateful Silero VAD v6 ONNX adapter without a Torch dependency."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from open_voice_agent.vad.frame import PCM_SAMPLE_RATE, PCM_SAMPLES_PER_FRAME, PcmFrame


class SileroVadOnnx:
    """Run the pinned Silero model one canonical PCM frame at a time."""

    def __init__(self, model_path: Path) -> None:
        try:
            import numpy as np
            import onnxruntime as ort  # type: ignore[import-untyped]
        except ImportError as error:
            raise RuntimeError("install the 'vad' extra to use SileroVadOnnx") from error

        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session: Any = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._np: Any = np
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
                "sr": self._np.array(PCM_SAMPLE_RATE, dtype=self._np.int64),
            },
        )
        self._context = model_input[:, -64:]
        probability = float(cast(Any, output).reshape(-1)[0])
        if not 0.0 <= probability <= 1.0:
            raise RuntimeError(f"model returned invalid probability: {probability}")
        return probability
