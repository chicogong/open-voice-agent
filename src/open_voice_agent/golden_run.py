"""One-command software Golden Run for a complete voice-agent turn."""

from __future__ import annotations

import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.runtime import AgentProviders, AgentSession, AgentSessionConfig
from open_voice_agent.runtime.audio import AudioFrame
from open_voice_agent.runtime.events import SessionEvent
from open_voice_agent.runtime.replay import AgentSessionReplay, ReplayUtterance
from open_voice_agent.vad.frame import PcmFrame


@dataclass(frozen=True, slots=True)
class GoldenRunReport:
    """Machine-readable evidence for one complete software voice turn."""

    status: str
    engine: str
    providers: dict[str, str]
    audio_input: str
    audio_output: str
    input_duration_ms: int
    ready_ms: float
    turn_ms: float
    total_ms: float
    transcript: str
    response: str
    generated_frames: int
    sent_frames: int
    played_frames: int
    output_duration_ms: int
    event_types: tuple[str, ...]
    evidence_boundary: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def bundled_sample_path() -> Path:
    return Path(__file__).parent / "browser" / "sample-question.wav"


def _load_wave_frames(path: Path) -> tuple[tuple[PcmFrame, ...], int]:
    with wave.open(str(path), "rb") as source:
        input_format = PcmInputFormat(
            source.getframerate(),
            source.getnchannels(),
            source.getsampwidth(),
        )
        duration_ms = round(source.getnframes() / source.getframerate() * 1000)
        raw = source.readframes(source.getnframes())

    normalizer = StreamingPcmNormalizer(input_format)
    frames: list[PcmFrame] = []
    for offset in range(0, len(raw), 4_096):
        frames.extend(normalizer.push(raw[offset : offset + 4_096]))
    frames.extend(normalizer.flush(pad=True))
    if not frames:
        raise ValueError("Golden Run audio contains no complete PCM frames")
    return tuple(frames), duration_ms


def _write_output_wave(path: Path, frames: list[AudioFrame]) -> int:
    if not frames:
        raise RuntimeError("TTS produced no audio frames")
    sample_rates = {frame.sample_rate for frame in frames}
    if len(sample_rates) != 1:
        raise RuntimeError("TTS changed sample rate during one turn")
    sample_rate = sample_rates.pop()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(sample_rate)
        destination.writeframes(b"".join(frame.payload for frame in frames))

    with wave.open(str(path), "rb") as evidence:
        if evidence.getnframes() <= 0 or evidence.getframerate() != sample_rate:
            raise RuntimeError("Golden Run output is not a decodable PCM WAV")
        return round(evidence.getnframes() / evidence.getframerate() * 1000)


async def execute_golden_run(
    *,
    audio_path: Path,
    output_path: Path,
    providers: AgentProviders,
    provider_names: dict[str, str],
) -> GoldenRunReport:
    """Run one real session turn with injected providers and persist audio evidence."""

    started = time.perf_counter()
    frames, input_duration_ms = _load_wave_frames(audio_path)
    emitted_audio: list[AudioFrame] = []
    event_types: list[str] = []

    async def emit(event: SessionEvent) -> None:
        event_types.append(type(event).__name__)

    async def emit_audio(frame: AudioFrame) -> None:
        emitted_audio.append(frame)

    session = AgentSession.from_config(
        AgentSessionConfig(session_id="golden-run", own_providers=True),
        providers,
        emit=emit,
        emit_audio=emit_audio,
    )
    try:
        await session.warmup()
        ready_at = time.perf_counter()
        replay = AgentSessionReplay(session)
        result = await replay.run(ReplayUtterance(frames=frames))
        turn_finished = time.perf_counter()

        for frame in emitted_audio:
            await session.acknowledge_playback_started(result.turn_id, frame.frame_id)
            await session.acknowledge_played(result.turn_id, frame.frame_id)
        await session.wait_event_sink_idle()
        output_duration_ms = _write_output_wave(output_path, emitted_audio)
        finished = time.perf_counter()

        transcript = next(
            (item.text.strip() for item in reversed(result.transcripts) if item.is_final and item.text.strip()),
            "",
        )
        if not transcript:
            raise RuntimeError("ASR produced no final transcript")
        if not result.response_text.strip():
            raise RuntimeError("LLM produced no response")
        playback = session.playback.snapshot(session.round_id_for_turn(result.turn_id))
        if playback.played_frames != len(emitted_audio):
            raise RuntimeError("not every generated audio frame was acknowledged")

        return GoldenRunReport(
            status="PASS",
            engine="cascade",
            providers=provider_names,
            audio_input=str(audio_path),
            audio_output=str(output_path),
            input_duration_ms=input_duration_ms,
            ready_ms=round((ready_at - started) * 1000, 1),
            turn_ms=round((turn_finished - ready_at) * 1000, 1),
            total_ms=round((finished - started) * 1000, 1),
            transcript=transcript,
            response=result.response_text.strip(),
            generated_frames=playback.generated_frames,
            sent_frames=playback.sent_frames,
            played_frames=playback.played_frames,
            output_duration_ms=output_duration_ms,
            event_types=tuple(event_types),
            evidence_boundary=(
                "software playback acknowledgement only; physical microphone, speaker, echo, and audible "
                "barge-in require the separate device gate"
            ),
        )
    finally:
        await session.close()


async def run_local_golden_run(
    *,
    audio_path: Path,
    output_path: Path,
) -> GoldenRunReport:
    """Build the recommended local providers and execute one complete turn."""

    from open_voice_agent.asr.model_store import ensure_x_asr_model
    from open_voice_agent.asr.sherpa import SherpaOnnxRecognizer
    from open_voice_agent.diagnostics import (
        RECOMMENDED_LLM_MODEL,
        RECOMMENDED_OLLAMA_URL,
        RECOMMENDED_TTS_SPEAKER,
        RECOMMENDED_TTS_SPEED,
    )
    from open_voice_agent.llm import OllamaStreamingLlm
    from open_voice_agent.tts import KokoroStreamingTts, ensure_kokoro_model

    asr = SherpaOnnxRecognizer.from_model_dir(ensure_x_asr_model())
    llm = OllamaStreamingLlm(
        base_url=RECOMMENDED_OLLAMA_URL,
        model=RECOMMENDED_LLM_MODEL,
    )
    tts = KokoroStreamingTts.from_model_dir(
        ensure_kokoro_model(),
        speaker_id=RECOMMENDED_TTS_SPEAKER,
        speed=RECOMMENDED_TTS_SPEED,
    )
    return await execute_golden_run(
        audio_path=audio_path,
        output_path=output_path,
        providers=AgentProviders(asr=asr, llm=llm, tts=tts),
        provider_names={
            "asr": "X-ASR/sherpa-onnx",
            "llm": f"Ollama/{RECOMMENDED_LLM_MODEL}",
            "tts": "Kokoro/sherpa-onnx",
        },
    )
