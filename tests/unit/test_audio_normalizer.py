import math
from collections.abc import Iterable

import numpy as np
import pytest

from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.vad.frame import PCM_FRAME_BYTES


def _tone(*, frequency: float, sample_rate: int, seconds: float = 1.0, amplitude: float = 0.6) -> bytes:
    times = np.arange(round(sample_rate * seconds), dtype=np.float64) / sample_rate
    samples = np.rint(np.sin(2 * math.pi * frequency * times) * amplitude * 32767)
    return samples.astype("<i2").tobytes()


def _normalize(data: bytes, chunks: Iterable[int], *, channels: int = 1) -> tuple[bytes, int]:
    normalizer = StreamingPcmNormalizer(PcmInputFormat(48_000, channels))
    frames = []
    offset = 0
    for size in chunks:
        frames.extend(normalizer.push(data[offset : offset + size]))
        offset += size
    frames.extend(normalizer.push(data[offset:]))
    frames.extend(normalizer.flush())
    remainder = normalizer.buffered_output_samples
    return b"".join(frame.data for frame in frames), remainder


def _rms(data: bytes) -> float:
    samples = np.frombuffer(data, dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(np.square(samples))))


def test_rejects_unsupported_input_formats() -> None:
    with pytest.raises(ValueError, match="positive"):
        PcmInputFormat(0)
    with pytest.raises(ValueError, match="channels"):
        PcmInputFormat(48_000, channels=3)
    with pytest.raises(ValueError, match="PCM16"):
        PcmInputFormat(48_000, sample_width=4)


def test_direct_16khz_path_buffers_exact_vad_frames() -> None:
    normalizer = StreamingPcmNormalizer(PcmInputFormat(16_000))
    data = _tone(frequency=1_000, sample_rate=16_000, seconds=0.064)

    frames = normalizer.push(data[:777]) + normalizer.push(data[777:])

    assert [frame.sequence for frame in frames] == [0, 1]
    assert b"".join(frame.data for frame in frames) == data
    assert normalizer.flush() == ()


def test_48khz_result_is_invariant_to_odd_chunk_boundaries() -> None:
    data = _tone(frequency=1_000, sample_rate=48_000)

    contiguous, contiguous_remainder = _normalize(data, [])
    fragmented, fragmented_remainder = _normalize(data, [1, 7, 128, 3, 4097, 2, 9999])

    contiguous_samples = np.frombuffer(contiguous, dtype="<i2").astype(np.int32)
    fragmented_samples = np.frombuffer(fragmented, dtype="<i2").astype(np.int32)
    assert np.max(np.abs(fragmented_samples - contiguous_samples)) <= 2
    assert fragmented_remainder == contiguous_remainder == 128
    assert len(contiguous) // 2 + contiguous_remainder == 16_000


def test_resampler_preserves_passband_and_rejects_aliases() -> None:
    passband, _ = _normalize(_tone(frequency=1_000, sample_rate=48_000), [])
    stopband, _ = _normalize(_tone(frequency=12_000, sample_rate=48_000), [])
    source_rms = _rms(_tone(frequency=1_000, sample_rate=48_000))

    assert _rms(passband) / source_rms == pytest.approx(1.0, rel=0.02)
    assert _rms(stopband) / _rms(passband) < 0.01


def test_stereo_is_downmixed_before_resampling() -> None:
    left = np.frombuffer(_tone(frequency=1_000, sample_rate=48_000), dtype="<i2")
    stereo = np.column_stack((left, -left)).astype("<i2").tobytes()

    normalized, _ = _normalize(stereo, [5, 3001, 2], channels=2)

    assert _rms(normalized) < 1


def test_flush_can_pad_last_frame_and_then_requires_reset() -> None:
    normalizer = StreamingPcmNormalizer(PcmInputFormat(48_000))
    normalizer.push(_tone(frequency=1_000, sample_rate=48_000, seconds=0.01))

    frames = normalizer.flush(pad=True)

    assert len(frames) == 1
    assert len(frames[0].data) == PCM_FRAME_BYTES
    with pytest.raises(RuntimeError, match="after flush"):
        normalizer.push(b"\x00\x00")

    normalizer.reset()
    assert normalizer.push(bytes(48_000 // 100 * 2)) == ()
    reset_frames = normalizer.flush(pad=True)
    assert reset_frames[0].sequence == 0


def test_flush_rejects_incomplete_interleaved_sample() -> None:
    normalizer = StreamingPcmNormalizer(PcmInputFormat(48_000, channels=2))
    normalizer.push(b"\x00")

    with pytest.raises(ValueError, match="complete interleaved sample"):
        normalizer.flush()


@pytest.mark.parametrize(("sample_rate", "channels"), [(8_000, 1), (44_100, 1), (48_000, 2)])
def test_preserves_duration_across_common_device_formats(sample_rate: int, channels: int) -> None:
    seconds = 10
    normalizer = StreamingPcmNormalizer(PcmInputFormat(sample_rate, channels))
    block = bytes(sample_rate // 10 * channels * 2)
    frame_count = 0

    for _ in range(seconds * 10):
        frame_count += len(normalizer.push(block[:1]))
        frame_count += len(normalizer.push(block[1:509]))
        frame_count += len(normalizer.push(block[509:]))
    frame_count += len(normalizer.flush())

    normalized_samples = frame_count * 512 + normalizer.buffered_output_samples
    assert normalized_samples == seconds * 16_000
