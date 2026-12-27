"""Per-connection browser PCM normalization and VAD session state machine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic_ns

from open_voice_agent.asr.model import StreamingAsr
from open_voice_agent.audio import PcmInputFormat, StreamingPcmNormalizer
from open_voice_agent.protocol import (
    FeatureStatus,
    HelloMessage,
    LevelMessage,
    PcmFormat,
    ReadyMessage,
    ServerMessage,
    StoppedMessage,
    VadEventMessage,
    VadFormat,
)
from open_voice_agent.runtime.turn_bridge import TurnDecisionEngine
from open_voice_agent.vad import AudioDRC, VadProcessor
from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.model import VadProbabilityModel
from open_voice_agent.vad.policy import (
    AdaptiveVadPolicy,
    DynamicSilenceConfig,
    VadEndpointPolicy,
    VadEvent,
    VadEventType,
)
from open_voice_agent.vad.profiles import get_vad_profile

MAX_AUDIO_CHUNK_BYTES = 256 * 1024
LEVEL_REPORT_FRAMES = 5

ModelFactory = Callable[[], VadProbabilityModel]
AsrFactory = Callable[[], StreamingAsr]
TurnEngineFactory = Callable[[], TurnDecisionEngine]
Clock = Callable[[], int]


@dataclass(frozen=True, slots=True)
class SpeechStartAction:
    message: VadEventMessage
    pre_roll: tuple[PcmFrame, ...]
    at_ms: int
    observed_ns: int


@dataclass(frozen=True, slots=True)
class SpeechFrameAction:
    frame: PcmFrame
    at_ms: int
    observed_ns: int


@dataclass(frozen=True, slots=True)
class SpeechEndAction:
    message: VadEventMessage | None
    frame: PcmFrame | None
    at_ms: int
    observed_ns: int


BrowserOutput = ServerMessage | SpeechStartAction | SpeechFrameAction | SpeechEndAction


class BrowserVadSession:
    """Own normalization and recurrent VAD state for one browser connection."""

    def __init__(
        self,
        model_factory: ModelFactory,
        *,
        asr_enabled: bool = False,
        llm_enabled: bool = False,
        tts_enabled: bool = False,
        knowledge_enabled: bool | None = None,
        memory_enabled: bool | None = None,
        tool_names: tuple[str, ...] | None = None,
        vad_profile: str = "responsive",
        policy_factory: Callable[[], VadEndpointPolicy] | None = None,
        mode: str | None = None,
        drc_factory: Callable[[], AudioDRC] | None = None,
        clock: Clock = monotonic_ns,
    ) -> None:
        self._model_factory = model_factory
        self._asr_enabled = asr_enabled
        self._llm_enabled = llm_enabled
        self._tts_enabled = tts_enabled
        self._knowledge_enabled = knowledge_enabled
        self._memory_enabled = memory_enabled
        self._tool_names = tool_names
        self._vad_profile = vad_profile
        self._policy_factory = policy_factory or get_vad_profile(vad_profile).build_policy
        self._mode = mode
        self._drc_factory = drc_factory
        self._clock = clock
        self._normalizer: StreamingPcmNormalizer | None = None
        self._processor: VadProcessor | None = None
        self._drc: AudioDRC | None = None
        self._speech_active = False
        self._processed_frames = 0
        self._last_reported_frame = 0
        self._peak_probability = 0.0
        self._ended = False

    @property
    def started(self) -> bool:
        return self._normalizer is not None

    def start(self, message: HelloMessage) -> ReadyMessage:
        if self.started:
            raise ValueError("audio stream is already initialized")
        input_format = PcmInputFormat(message.sample_rate, message.channels, message.sample_width)
        self._normalizer = StreamingPcmNormalizer(input_format)
        self._processor = VadProcessor(self._model_factory(), policy=self._policy_factory())
        self._drc = self._drc_factory() if self._drc_factory is not None else None
        return ReadyMessage(
            input=PcmFormat(message.sample_rate, message.channels, message.sample_width),
            vad=VadFormat(sample_rate=16_000, channels=1, frame_samples=512, frame_ms=32),
            asr=FeatureStatus(self._asr_enabled),
            llm=FeatureStatus(self._llm_enabled),
            tts=FeatureStatus(self._tts_enabled),
            knowledge=(
                FeatureStatus(self._knowledge_enabled)
                if self._knowledge_enabled is not None
                else None
            ),
            memory=(
                FeatureStatus(self._memory_enabled)
                if self._memory_enabled is not None
                else None
            ),
            tools=self._tool_names,
            vad_profile=self._vad_profile if self._vad_profile != "responsive" else None,
            mode=self._mode,
        )

    def push(self, data: bytes) -> list[BrowserOutput]:
        if not self.started or self._normalizer is None:
            raise ValueError("audio stream is not initialized")
        if self._ended:
            raise ValueError("audio stream has ended")
        if not data:
            return []
        if len(data) > MAX_AUDIO_CHUNK_BYTES:
            raise ValueError(f"audio chunk exceeds {MAX_AUDIO_CHUNK_BYTES} bytes")
        return self._process_frames(self._normalizer.push(data))

    def finish(self) -> list[BrowserOutput]:
        if not self.started or self._normalizer is None:
            raise ValueError("audio stream is not initialized")
        if self._ended:
            return []
        self._ended = True
        messages = self._process_frames(self._normalizer.flush(pad=True))
        if self._speech_active:
            messages.append(
                SpeechEndAction(
                    message=None,
                    frame=None,
                    at_ms=self._processed_frames * 32,
                    observed_ns=self._clock(),
                )
            )
            self._speech_active = False
        messages.append(
            StoppedMessage(
                processed_frames=self._processed_frames,
                audio_duration_ms=self._processed_frames * 32,
                peak_probability=round(self._peak_probability, 6),
            )
        )
        return messages

    def _process_frames(self, frames: tuple[PcmFrame, ...]) -> list[BrowserOutput]:
        if self._processor is None:
            raise ValueError("audio stream is not initialized")
        messages: list[BrowserOutput] = []
        latest_probability = 0.0
        latest_energy = -120.0
        for frame in frames:
            if self._drc is not None:
                frame = self._drc.process_frame(frame)
            probability, event = self._processor.process(frame)
            latest_probability = probability
            latest_energy = frame.rms_dbfs
            self._peak_probability = max(self._peak_probability, probability)
            self._processed_frames += 1
            observed_ns = self._clock()
            at_ms = self._processed_frames * 32
            if event is not None and event.type is VadEventType.SPEECH_START:
                self._speech_active = True
                messages.append(
                    SpeechStartAction(
                        message=self._vad_message(event),
                        pre_roll=event.pre_roll,
                        at_ms=at_ms,
                        observed_ns=observed_ns,
                    )
                )
            elif event is not None and event.type is VadEventType.SPEECH_END:
                messages.append(
                    SpeechEndAction(
                        message=self._vad_message(event),
                        frame=frame if self._speech_active else None,
                        at_ms=at_ms,
                        observed_ns=observed_ns,
                    )
                )
                self._speech_active = False
            elif self._speech_active:
                messages.append(SpeechFrameAction(frame, at_ms, observed_ns))
            elif event is not None:
                messages.append(self._vad_message(event))

        if self._processed_frames - self._last_reported_frame >= LEVEL_REPORT_FRAMES:
            self._last_reported_frame = self._processed_frames
            messages.append(
                LevelMessage(
                    processed_frames=self._processed_frames,
                    audio_duration_ms=self._processed_frames * 32,
                    probability=round(latest_probability, 6),
                    peak_probability=round(self._peak_probability, 6),
                    energy_dbfs=round(latest_energy, 2),
                    state=self._processor.policy.state.value,
                )
            )
        return messages

    def _vad_message(self, event: VadEvent) -> VadEventMessage:
        return VadEventMessage(
            event=event.type.value,
            at_ms=event.frame_sequence * 32,
            probability=round(event.probability, 6),
            energy_dbfs=round(event.energy_dbfs, 2),
            noise_floor_dbfs=round(event.noise_floor_dbfs, 2),
            speech_duration_ms=event.speech_duration_ms,
        )

    def update_vad_config(
        self,
        *,
        end_silence_ms: int | None = None,
        dynamic_silence: DynamicSilenceConfig | None = None,
        update_dynamic_silence: bool = False,
    ) -> bool:
        """Hot-update live AdaptiveVadPolicy parameters if the session has started."""
        if self._processor is None:
            return False
        policy = self._processor.policy
        if not isinstance(policy, AdaptiveVadPolicy):
            return False
        policy.update_config(
            end_silence_ms=end_silence_ms,
            dynamic_silence=dynamic_silence,
            update_dynamic_silence=update_dynamic_silence,
        )
        return True
