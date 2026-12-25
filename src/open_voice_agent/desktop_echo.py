"""Suppress coherent playback leakage on routes without Apple voice processing."""

import os
import sys
from collections.abc import Iterator

import numpy as np

from open_voice_agent.audio.normalizer import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.desktop_aec import load_echo
from open_voice_agent.vad import PCM_SAMPLES_PER_FRAME, PcmFrame


class EchoFilter:
    """Estimate delay and subtract only the correlated component, never gate the mic."""

    def __init__(self) -> None:
        self.history = np.zeros(8 * PCM_SAMPLES_PER_FRAME, dtype=np.float32)
        self.matches = 0

    def clean(self, frame: PcmFrame, reference: PcmFrame) -> PcmFrame:
        n = PCM_SAMPLES_PER_FRAME
        history = self.history
        history[:-n] = history[n:]
        history[-n:] = np.frombuffer(reference.data, dtype="<i2")
        self.coherence = 0.0
        if not history.any():
            return frame
        mic = np.frombuffer(frame.data, dtype="<i2").astype(np.float32)
        energy = float(mic @ mic)
        if energy < n * 16:
            return frame
        dots = np.correlate(history, mic, mode="valid")
        sums = np.cumsum(np.r_[0.0, history * history], dtype=np.float64)
        power = sums[n:] - sums[:-n]
        coherence = dots**2 / (np.maximum(power, n * 64) * energy)
        offset = int(coherence.argmax())
        self.coherence = float(coherence[offset])
        if coherence[offset] < 0.36 or power[offset] < n * 64:
            return frame
        gain = dots[offset] / power[offset]
        residual = mic - gain * history[offset : offset + n]
        self.matches += 1
        return PcmFrame(frame.sequence, residual.clip(-32768, 32767).astype("<i2").tobytes())


class PairedInput:
    """Interleaved mic and playback PCM with identical resampling delay."""

    def __init__(self, rate: int) -> None:
        self.mic = StreamingPcmNormalizer(PcmInputFormat(rate), quality="LQ")
        self.ref = StreamingPcmNormalizer(PcmInputFormat(rate), quality="LQ")
        self.echo = EchoFilter()
        self.adaptive = load_echo()
        self.tail = 0
        self.debug = bool(os.getenv("OVA_AEC_DIAG"))
        self.pending = b""

    def push(self, data: bytes) -> Iterator[PcmFrame]:
        raw = self.pending + data
        end = len(raw) // 4 * 4
        self.pending = raw[end:]
        if not end:
            return
        samples = np.frombuffer(raw[:end], dtype="<i2")
        mic = self.mic.push(samples[::2].tobytes())
        ref = self.ref.push(samples[1::2].tobytes())
        for frame, reference in zip(mic, ref, strict=True):
            if self.adaptive is None:
                yield self.echo.clean(frame, reference)
            else:
                # Keep the adaptive filter learning through playback. During convergence,
                # attenuate strongly correlated residuals, releasing on independent speech.
                self.echo.clean(frame, reference)
                clean = self.adaptive.clean(frame.data, reference.data)
                if self.echo.coherence > 0.20:
                    self.tail = 3
                if self.tail:
                    self.tail -= 1
                    clean = (np.frombuffer(clean, dtype="<i2") // 128).astype("<i2").tobytes()
                result = PcmFrame(frame.sequence, clean)
                if self.debug and frame.sequence % 3 == 0:
                    print(
                        "dsp",
                        frame.sequence,
                        round(frame.rms_dbfs),
                        round(reference.rms_dbfs),
                        round(self.echo.coherence, 2),
                        round(result.rms_dbfs),
                        file=sys.stderr,
                    )
                yield result
