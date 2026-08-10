"""Normalize chunked PCM16 input into the canonical VAD frame format."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
import soxr  # type: ignore[import-untyped]

from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PCM_SAMPLE_RATE, PcmFrame


@dataclass(frozen=True, slots=True)
class PcmInputFormat:
    """Format of an interleaved, little-endian signed PCM16 stream."""

    sample_rate: int
    channels: int = 1
    sample_width: int = 2

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        if self.sample_width != 2:
            raise ValueError("only signed PCM16 input is supported")

    @property
    def sample_stride(self) -> int:
        return self.channels * self.sample_width


class StreamingPcmNormalizer:
    """Downmix and resample arbitrary chunks into 16kHz mono 32ms frames.

    One instance belongs to one continuous audio stream. Call ``flush`` at EOF
    and ``reset`` before reusing the instance for an independent stream.
    """

    def __init__(self, input_format: PcmInputFormat, *, quality: str = "HQ") -> None:
        self.input_format = input_format
        self.quality = quality
        self._input = bytearray()
        self._output = bytearray()
        self._sequence = 0
        self._ended = False
        self._resampler: soxr.ResampleStream | None = None
        self._create_resampler()

    @property
    def buffered_input_bytes(self) -> int:
        return len(self._input)

    @property
    def buffered_output_samples(self) -> int:
        return len(self._output) // 2

    def push(self, data: bytes) -> tuple[PcmFrame, ...]:
        """Consume a possibly unaligned PCM chunk and return complete frames."""
        if self._ended:
            raise RuntimeError("cannot push after flush; call reset first")
        if not data:
            return ()

        self._input.extend(data)
        aligned_bytes = len(self._input) - len(self._input) % self.input_format.sample_stride
        if aligned_bytes == 0:
            return ()

        raw = bytes(self._input[:aligned_bytes])
        del self._input[:aligned_bytes]
        mono = self._decode_and_downmix(raw)
        self._append_samples(self._resample(mono, last=False))
        return self._take_frames()

    def flush(self, *, pad: bool = False) -> tuple[PcmFrame, ...]:
        """End the stream, optionally zero-padding its final partial VAD frame."""
        if self._ended:
            return ()
        if self._input:
            raise ValueError(
                f"stream ended with {len(self._input)} byte(s) that do not form a complete interleaved sample"
            )

        self._ended = True
        if self._resampler is not None:
            empty = np.empty(0, dtype=np.int16)
            self._append_samples(self._resampler.resample_chunk(empty, last=True))

        frames = list(self._take_frames())
        if pad and self._output:
            self._output.extend(bytes(PCM_FRAME_BYTES - len(self._output)))
            frames.extend(self._take_frames())
        return tuple(frames)

    def reset(self) -> None:
        """Discard buffered data and start an independent stream at sequence zero."""
        self._input.clear()
        self._output.clear()
        self._sequence = 0
        self._ended = False
        self._create_resampler()

    def _create_resampler(self) -> None:
        if self.input_format.sample_rate == PCM_SAMPLE_RATE:
            self._resampler = None
            return
        self._resampler = soxr.ResampleStream(
            self.input_format.sample_rate,
            PCM_SAMPLE_RATE,
            1,
            dtype="int16",
            quality=self.quality,
        )

    def _decode_and_downmix(self, raw: bytes) -> npt.NDArray[np.int16]:
        samples = np.frombuffer(raw, dtype="<i2")
        if self.input_format.channels == 1:
            return samples.astype(np.int16, copy=False)
        channels = samples.reshape(-1, self.input_format.channels).astype(np.int32)
        mono = np.rint(channels.mean(axis=1)).clip(-32768, 32767)
        return cast(npt.NDArray[np.int16], mono.astype(np.int16))

    def _resample(self, samples: npt.NDArray[np.int16], *, last: bool) -> npt.NDArray[np.int16]:
        if self._resampler is None:
            return samples
        result = self._resampler.resample_chunk(samples, last=last)
        return cast(npt.NDArray[np.int16], np.asarray(result, dtype=np.int16))

    def _append_samples(self, samples: npt.NDArray[np.int16]) -> None:
        self._output.extend(samples.astype("<i2", copy=False).tobytes())

    def _take_frames(self) -> tuple[PcmFrame, ...]:
        frames: list[PcmFrame] = []
        while len(self._output) >= PCM_FRAME_BYTES:
            data = bytes(self._output[:PCM_FRAME_BYTES])
            del self._output[:PCM_FRAME_BYTES]
            frames.append(PcmFrame(sequence=self._sequence, data=data))
            self._sequence += 1
        return tuple(frames)
