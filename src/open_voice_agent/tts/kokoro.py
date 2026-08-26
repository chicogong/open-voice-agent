"""Streaming Kokoro TTS adapter backed by sherpa-onnx callbacks."""

from __future__ import annotations

import asyncio
import itertools
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.providers import CancellationMode, ProviderCapabilities, ProviderStage
from open_voice_agent.tts.model_store import KokoroModelFiles
from open_voice_agent.tts.sentences import normalize_speakable_text


class KokoroStreamingTts:
    """Generate callback-sized PCM16 frames and stop promptly on cancellation."""

    capabilities = ProviderCapabilities(
        stage=ProviderStage.TTS,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
        languages=("zh", "en"),
        sample_rates=(24_000,),
    )

    def __init__(
        self,
        files: KokoroModelFiles,
        *,
        speaker_id: int = 30,
        speed: float = 1.0,
        num_threads: int = 4,
    ) -> None:
        if speaker_id < 0:
            raise ValueError("speaker_id must not be negative")
        if speed <= 0:
            raise ValueError("speed must be positive")
        if num_threads <= 0:
            raise ValueError("num_threads must be positive")
        try:
            import numpy as np
            import sherpa_onnx
        except ImportError as error:
            raise RuntimeError("install the 'tts' extra to use KokoroStreamingTts") from error

        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(files.model),
                    voices=str(files.voices),
                    tokens=str(files.tokens),
                    data_dir=str(files.data_dir),
                    lexicon=f"{files.lexicon_us},{files.lexicon_zh}",
                ),
                num_threads=num_threads,
                provider="cpu",
            ),
            rule_fsts=",".join(str(path) for path in files.rule_fsts),
            max_num_sentences=1,
        )
        if not config.validate():
            raise ValueError("invalid Kokoro TTS model configuration")
        self._np: Any = np
        self._tts: Any = sherpa_onnx.OfflineTts(config)
        if speaker_id >= int(self._tts.num_speakers):
            raise ValueError(f"speaker_id must be below {self._tts.num_speakers}")
        self.speaker_id = speaker_id
        self.speed = speed
        self.sample_rate = int(self._tts.sample_rate)
        self.num_speakers = int(self._tts.num_speakers)
        self._frame_ids = itertools.count(1)
        self._generation_lock = threading.Lock()

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        speaker_id: int = 30,
        speed: float = 1.0,
        num_threads: int = 4,
    ) -> KokoroStreamingTts:
        return cls(
            KokoroModelFiles.from_directory(model_dir),
            speaker_id=speaker_id,
            speed=speed,
            num_threads=num_threads,
        )

    async def synthesize(self, text: str, *, round_id: str) -> AsyncIterator[AudioFrame]:
        speakable = normalize_speakable_text(text)
        if not speakable:
            return
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[AudioFrame | BaseException | None] = asyncio.Queue()
        stop = threading.Event()

        def generate() -> None:
            error: BaseException | None = None

            def callback(samples: Any, progress: float) -> int:
                nonlocal error
                if stop.is_set():
                    return 0
                values = self._np.asarray(samples, dtype=self._np.float32)
                if values.size == 0:
                    return 1
                if not bool(self._np.isfinite(values).all()):
                    error = RuntimeError(f"Kokoro produced non-finite audio for speaker {self.speaker_id}")
                    return 0
                pcm = self._np.clip(values * 32767.0, -32768, 32767).astype("<i2").tobytes()
                frame_id = f"{round_id}-{next(self._frame_ids):06d}"
                duration_ms = max(1, round(values.size / self.sample_rate * 1000))
                frame = AudioFrame(
                    round_id=round_id,
                    frame_id=frame_id,
                    payload=pcm,
                    duration_ms=duration_ms,
                    text=speakable if progress >= 0.999 else "",
                    sample_rate=self.sample_rate,
                )
                loop.call_soon_threadsafe(queue.put_nowait, frame)
                # sherpa-onnx's native API uses 1=continue and 0=stop.
                return 1

            try:
                with self._generation_lock:
                    if not stop.is_set():
                        self._tts.generate(
                            text=speakable,
                            sid=self.speaker_id,
                            speed=self.speed,
                            callback=callback,
                        )
                if error is not None:
                    raise error
            except BaseException as caught:
                loop.call_soon_threadsafe(queue.put_nowait, caught)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        worker = asyncio.create_task(asyncio.to_thread(generate), name=f"kokoro:{round_id}")
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            try:
                await asyncio.wait_for(asyncio.shield(worker), timeout=2.0)
            except (TimeoutError, asyncio.CancelledError):
                pass
