"""Local, bounded macOS duplex worker. PCM16 stdin, transient JSON lines stdout."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from open_voice_agent.asr import SherpaOnnxRecognizer
from open_voice_agent.asr.model import StreamingAsr
from open_voice_agent.audio.normalizer import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.desktop_echo import PairedInput
from open_voice_agent.vad import (
    PCM_FRAME_MS,
    AdaptiveVadPolicy,
    PcmFrame,
    SileroVadOnnx,
    VadEventType,
    VadProcessor,
    get_vad_profile,
)


class DuplexInput:
    """Keep one decoder warm across utterances and emit onset before any transcript."""

    def __init__(self, vad: VadProcessor, asr: StreamingAsr) -> None:
        self.vad = vad
        self.asr = asr
        self.onset: int | None = None

    def accept(self, frame: PcmFrame) -> Iterator[dict[str, str | int]]:
        _, event = self.vad.process(frame)
        if event and event.type == VadEventType.SPEECH_START:
            self.onset = frame.sequence
            yield {"type": "onset", "at": frame.start_ms + PCM_FRAME_MS}
            for buffered in event.pre_roll:
                self.asr.accept(buffered)
            return
        if self.onset is None:
            return
        partial = self.asr.accept(frame)
        if partial:
            yield {"type": "partial", "text": partial.text}
        if (event and event.type == VadEventType.SPEECH_END) or (frame.sequence - self.onset) * PCM_FRAME_MS >= 20000:
            # Never submit a truncated command at the capture limit.
            final = self.asr.finish() if event and event.type == VadEventType.SPEECH_END else None
            self.asr.reset()
            self.onset = None
            if not event:
                self.vad.reset()
            yield {"type": "final", "text": final.text if final else "", "at": frame.start_ms + PCM_FRAME_MS}


def main(directory: Path, rate: int, paired: bool = False) -> None:
    normalizer = PairedInput(rate) if paired else StreamingPcmNormalizer(PcmInputFormat(rate), quality="LQ")
    config = replace(get_vad_profile("fast").config, start_window_ms=96, end_silence_ms=256)
    vad = VadProcessor(SileroVadOnnx(directory / "silero_vad.onnx"), AdaptiveVadPolicy(config))
    if "--remote-asr" in sys.argv[3:]:
        from open_voice_agent.desktop_remote import listen

        try:
            asyncio.run(listen(normalizer, vad))
        except Exception:
            raise SystemExit(1) from None
        return
    pipeline = DuplexInput(vad, SherpaOnnxRecognizer.from_model_dir(directory / "x-asr").create_stream())
    print('{"type":"ready"}', flush=True)
    while data := os.read(sys.stdin.fileno(), 8192):
        for frame in normalizer.push(data):
            for event in pipeline.accept(frame):
                print(json.dumps(event, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), "--paired" in sys.argv[3:])
