"""Streaming Silero VAD (ONNX v5) with pre-roll ring buffer and adaptive turn boundaries."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

FRAME_SAMPLES = 512  # 32 ms @ 16 kHz
FRAME_BYTES = FRAME_SAMPLES * 2  # PCM16LE
FRAME_MS = 32
CONTEXT_SAMPLES = 64


@dataclass(slots=True)
class VadEvent:
    kind: Literal["speech_start", "speech_chunk", "speech_end", "speech_abort", "silence"]
    pcm: bytes
    prob: float


class SileroVad:
    """Stateful 16 kHz streaming VAD producing clean speech segments without clipping."""

    def __init__(
        self,
        model_path: str = "",
        *,
        threshold: float = 0.5,
        silence_ms: int = 320,
        min_speech_ms: int = 160,
        pre_roll_ms: int = 256,
    ) -> None:
        self.threshold = threshold
        self.silence_frames = max(1, round(silence_ms / FRAME_MS))
        self.min_speech_frames = max(1, round(min_speech_ms / FRAME_MS))
        self.pre_roll_frames = max(1, round(pre_roll_ms / FRAME_MS))

        self._session = None
        if model_path and Path(model_path).exists():
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                model_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        self._sr = np.array(16_000, dtype=np.int64)

        self._buf = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=self.pre_roll_frames)
        self._in_speech = False
        self._speech_frames = 0
        self._silent_frames = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def set_silence_ms(self, silence_ms: int) -> None:
        self.silence_frames = max(1, round(silence_ms / FRAME_MS))

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        self._buf.clear()
        self._pre_roll.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._silent_frames = 0

    def _infer_prob(self, frame_pcm: bytes) -> float:
        audio = np.frombuffer(frame_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if self._session is None:
            # Deterministic RMS energy fallback for offline unit tests
            rms = float(np.sqrt(np.mean(audio * audio)))
            return min(1.0, rms * 12.0)

        x = np.concatenate([self._context, audio.reshape(1, FRAME_SAMPLES)], axis=1)
        self._context = x[:, -CONTEXT_SAMPLES:]
        out, self._state = self._session.run(
            None,
            {"input": x, "state": self._state, "sr": self._sr},
        )
        return float(out[0][0])

    def process(self, pcm_16k: bytes, *, silence_frames_override: int | None = None) -> list[VadEvent]:
        """Feed arbitrary-size 16 kHz PCM16LE bytes and emit 32ms VAD events."""
        self._buf.extend(pcm_16k)
        events: list[VadEvent] = []
        target_silence = (
            max(1, silence_frames_override)
            if silence_frames_override is not None
            else self.silence_frames
        )

        while len(self._buf) >= FRAME_BYTES:
            frame = bytes(self._buf[:FRAME_BYTES])
            del self._buf[:FRAME_BYTES]

            prob = self._infer_prob(frame)
            is_speech = prob >= self.threshold

            if not self._in_speech:
                if is_speech:
                    self._in_speech = True
                    self._speech_frames = 1
                    self._silent_frames = 0
                    prefix = b"".join(self._pre_roll) + frame
                    self._pre_roll.clear()
                    events.append(VadEvent("speech_start", prefix, prob))
                else:
                    self._pre_roll.append(frame)
                    events.append(VadEvent("silence", b"", prob))
            else:
                if is_speech:
                    self._speech_frames += 1
                    self._silent_frames = 0
                    events.append(VadEvent("speech_chunk", frame, prob))
                else:
                    self._silent_frames += 1
                    if self._silent_frames >= target_silence:
                        valid = self._speech_frames >= self.min_speech_frames
                        self._in_speech = False
                        self._speech_frames = 0
                        self._silent_frames = 0
                        if valid:
                            events.append(VadEvent("speech_end", frame, prob))
                        else:
                            events.append(VadEvent("speech_abort", b"", prob))
                    else:
                        events.append(VadEvent("speech_chunk", frame, prob))

        return events
