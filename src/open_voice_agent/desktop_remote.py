"""Explicitly selected remote microphone path. Local VAD, one ASR connection per microphone session."""

import asyncio
import json
import os
import sys

from open_voice_agent.asr.websocket import StreamingAsrConfig, WebSocketStreamingAsrProvider
from open_voice_agent.audio.normalizer import StreamingPcmNormalizer
from open_voice_agent.desktop_echo import PairedInput
from open_voice_agent.vad import VadEventType, VadProcessor


def emit(kind: str, text: str = "") -> None:
    print(json.dumps({"type": kind, "text": text}, ensure_ascii=False), flush=True)


async def listen(source: PairedInput | StreamingPcmNormalizer, vad: VadProcessor) -> None:
    provider = WebSocketStreamingAsrProvider(
        StreamingAsrConfig(
            url="ws://127.0.0.1:28302/ws/asr",
            protocol="json-pcm",
            connect_timeout_s=4,
            finish_timeout_s=2,
            require_final=True,
            require_reset_ack=True,
        )
    )
    stream = await provider.open_stream()
    start = None
    try:
        emit("ready")
        while data := await asyncio.to_thread(os.read, sys.stdin.fileno(), 8192):
            for frame in source.push(data):
                _, event = vad.process(frame)
                if event and event.type == VadEventType.SPEECH_START:
                    start = frame.start_ms
                    emit("onset")
                    for head in event.pre_roll:
                        await stream.send_audio(head)
                    continue
                if start is None:
                    continue
                partial = await stream.send_audio(frame)
                if partial:
                    emit("partial", partial.text)
                if event and event.type == VadEventType.SPEECH_END:
                    emit("endpoint")
                    result = await stream.finish()
                    emit("final", result.text if result else "")
                elif frame.start_ms - start >= 20000:
                    # Never interpret a truncated command.
                    emit("final")
                    vad.reset()
                else:
                    continue
                start = None
                await stream.reset()
    finally:
        await stream.aclose()
        await provider.aclose()
