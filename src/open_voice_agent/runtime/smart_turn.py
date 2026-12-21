"""Optional on-device semantic/acoustic End-of-Turn (EOT) predictors and SmartTurnEngine.

Keeps ``open-voice-agent`` zero-dependency by default: ``LinguisticEotPredictor``
and ``SmartTurnEngine`` use only the Python standard library, while
``OnnxEotPredictor`` lazily imports ``onnxruntime`` and ``numpy`` when the
optional ``smart-turn`` extra is installed.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from open_voice_agent.runtime.turn_bridge import (
    _DEFAULT_BACKCHANNELS,
    LocalRuleTurnConfig,
    TurnAction,
    TurnDirective,
)


@dataclass(frozen=True, slots=True)
class EotObservation:
    """Causal snapshot passed to an End-of-Turn predictor."""

    transcript: str
    is_final: bool
    pause_ms: int
    speech_ms: int
    assistant_speaking: bool
    tool_running: bool
    echo_likely: bool
    audio_pcm: bytes = b""
    sample_rate: int = 16_000


@dataclass(frozen=True, slots=True)
class EotPrediction:
    """Probabilistic End-of-Turn prediction returned by a local EOT model."""

    complete_probability: float
    backchannel_probability: float = 0.0
    incomplete_pause_probability: float = 0.0
    inference_ms: float = 0.0
    model_name: str = "unknown"

    def __post_init__(self) -> None:
        for field_name in (
            "complete_probability",
            "backchannel_probability",
            "incomplete_pause_probability",
        ):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be within [0.0, 1.0], got {value}")
        if self.inference_ms < 0.0:
            raise ValueError("inference_ms must be non-negative")


@runtime_checkable
class EndOfTurnPredictor(Protocol):
    """Protocol for pluggable semantic or acoustic End-of-Turn predictors."""

    def predict(self, observation: EotObservation) -> EotPrediction:
        """Estimate turn-completion, backchannel, and mid-thought pause probabilities."""


_ZH_TERMINAL_ENDINGS: tuple[str, ...] = ("。", "？", "！", "吗", "呢", "吧", "了", "呀", "啊")
_EN_TERMINAL_PUNCT: tuple[str, ...] = (".", "?", "!")

_ZH_HESITATION_SUFFIXES: tuple[str, ...] = (
    "然后",
    "就是",
    "那个",
    "但是",
    "因为",
    "所以",
    "如果",
    "而且",
    "或者",
    "比如",
    "另外",
    "还有",
    "主要",
    "其实",
    "这个",
    "那",
    "的",
    "，",
    "、",
    "...",
    "……",
)

_EN_HESITATION_TOKENS: frozenset[str] = frozenset(
    {
        "and",
        "but",
        "because",
        "so",
        "if",
        "or",
        "then",
        "um",
        "uh",
        "well",
        "like",
        "actually",
        "maybe",
        "with",
        "about",
        "to",
        "that",
    }
)

_TRAILING_WORD_RE = re.compile(r"([a-zA-Z']+)$")


class LinguisticEotPredictor:
    """Zero-dependency bilingual (ZH/EN) semantic + pause EOT scorer (<0.1ms CPU).

    Detects complete questions/statements for fast commit (~240ms) and trailing
    conjunctions/fillers so mid-thought pauses wait instead of interrupting.
    """

    model_name = "linguistic-eot-v1"

    def predict(self, observation: EotObservation) -> EotPrediction:
        started = time.perf_counter()
        raw = observation.transcript.strip()
        normalized = raw.lower().strip(" .,!?。，！？")

        if not raw:
            return EotPrediction(
                complete_probability=0.0,
                backchannel_probability=0.0,
                incomplete_pause_probability=0.0,
                inference_ms=(time.perf_counter() - started) * 1000.0,
                model_name=self.model_name,
            )

        if observation.assistant_speaking and normalized in _DEFAULT_BACKCHANNELS and observation.speech_ms <= 500:
            return EotPrediction(
                complete_probability=0.15,
                backchannel_probability=0.92,
                incomplete_pause_probability=0.0,
                inference_ms=(time.perf_counter() - started) * 1000.0,
                model_name=self.model_name,
            )

        incomplete_prob = 0.0
        complete_prob = 0.55

        en_match = _TRAILING_WORD_RE.search(raw.rstrip())
        trailing_en = en_match.group(1).lower() if en_match else ""

        if any(raw.endswith(suffix) for suffix in _ZH_HESITATION_SUFFIXES) or (
            trailing_en in _EN_HESITATION_TOKENS
        ):
            incomplete_prob = 0.85
            complete_prob = 0.16
        elif raw.endswith(_ZH_TERMINAL_ENDINGS) or raw.endswith(_EN_TERMINAL_PUNCT):
            complete_prob = 0.92 if observation.is_final else 0.84
            incomplete_prob = 0.05
        elif len(normalized) <= 2 and not observation.is_final:
            incomplete_prob = 0.72
            complete_prob = 0.25
        elif observation.is_final and observation.pause_ms >= 220:
            complete_prob = 0.80
            incomplete_prob = 0.10

        return EotPrediction(
            complete_probability=complete_prob,
            backchannel_probability=0.0,
            incomplete_pause_probability=incomplete_prob,
            inference_ms=(time.perf_counter() - started) * 1000.0,
            model_name=self.model_name,
        )


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _default_audio_features(observation: EotObservation, *, target_samples: int = 16_000) -> Any:
    """Convert raw 16-bit PCM bytes into a normalized float32 ``(1, target_samples)`` tensor."""
    import numpy as np

    if observation.audio_pcm:
        pcm = np.frombuffer(observation.audio_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        pcm = np.zeros(target_samples, dtype=np.float32)
    if pcm.shape[0] >= target_samples:
        window = pcm[-target_samples:]
    else:
        window = np.zeros(target_samples, dtype=np.float32)
        window[-pcm.shape[0] :] = pcm
    return window.reshape(1, target_samples)


class OnnxEotPredictor:
    """Optional on-device ONNX acoustic/semantic EOT model (requires ``smart-turn`` extra).

    Compatible with lightweight CPU ONNX turn-completion models (e.g. Pipecat Smart
    Turn v3 int8 ONNX or custom acoustic/prosodic EOT classifiers). Lazily imports
    ``onnxruntime`` and ``numpy`` so default installations remain zero-dependency.
    """

    def __init__(
        self,
        model_path: Path | str,
        *,
        feature_extractor: Callable[[EotObservation], Any] | None = None,
        session_factory: Callable[[str], Any] | None = None,
        model_name: str = "onnx-eot",
        target_samples: int = 16_000,
    ) -> None:
        resolved = Path(model_path)
        if session_factory is None and not resolved.is_file():
            raise FileNotFoundError(f"ONNX EOT model not found: {resolved}")
        self.model_path = resolved
        self.model_name = model_name
        self._target_samples = target_samples
        self._feature_extractor = feature_extractor or (
            lambda obs: _default_audio_features(obs, target_samples=self._target_samples)
        )
        if session_factory is not None:
            self._session = session_factory(str(resolved))
        else:
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError("install the 'smart-turn' extra to use OnnxEotPredictor") from error
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(resolved),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        inputs = self._session.get_inputs()
        if not inputs:
            raise ValueError("ONNX EOT model exposes no inputs")
        self._input_name: str = inputs[0].name

    @classmethod
    def is_available(cls) -> bool:
        try:
            import numpy  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    def predict(self, observation: EotObservation) -> EotPrediction:
        started = time.perf_counter()
        features = self._feature_extractor(observation)
        outputs = self._session.run(None, {self._input_name: features})
        raw_score = self._extract_scalar(outputs)
        prob = raw_score if 0.0 <= raw_score <= 1.0 else _sigmoid(raw_score)
        prob = max(0.0, min(1.0, prob))
        incomplete = max(0.0, min(1.0, 1.0 - prob))
        return EotPrediction(
            complete_probability=prob,
            backchannel_probability=0.0,
            incomplete_pause_probability=incomplete,
            inference_ms=(time.perf_counter() - started) * 1000.0,
            model_name=self.model_name,
        )

    @staticmethod
    def _extract_scalar(outputs: Any) -> float:
        if not outputs:
            raise RuntimeError("ONNX EOT model returned no outputs")
        value: Any = outputs[0]
        while isinstance(value, (list, tuple)) or hasattr(value, "ndim") and getattr(value, "ndim", 0) > 0:
            if hasattr(value, "flat"):
                value = value.flat[0]
                break
            if not value:
                raise RuntimeError("ONNX EOT model returned empty output")
            value = value[0]
        return float(value)


@dataclass(frozen=True, slots=True)
class SmartTurnConfig:
    """Configuration for ``SmartTurnEngine`` combining rules and EOT prediction."""

    min_pause_commit_ms: int = 500
    semantic_commit_threshold: float = 0.78
    semantic_fast_pause_ms: int = 240
    thinking_pause_grace_ms: int = 1200
    incomplete_threshold: float = 0.65
    barge_in_grace_ms: int = 220
    backchannel_max_speech_ms: int = 450
    decision_ttl_ms: int = 400
    max_audio_buffer_bytes: int = 32_000 * 4  # up to 4 seconds of 16kHz int16 PCM
    engine_name: str = "smart-turn-eot"

    def __post_init__(self) -> None:
        if self.min_pause_commit_ms <= 0:
            raise ValueError("min_pause_commit_ms must be positive")
        if self.thinking_pause_grace_ms < self.min_pause_commit_ms:
            raise ValueError("thinking_pause_grace_ms must be >= min_pause_commit_ms")
        if not 0.0 <= self.semantic_commit_threshold <= 1.0:
            raise ValueError("semantic_commit_threshold must be within [0.0, 1.0]")
        if not 0.0 <= self.incomplete_threshold <= 1.0:
            raise ValueError("incomplete_threshold must be within [0.0, 1.0]")

    def as_rule_config(self) -> LocalRuleTurnConfig:
        return LocalRuleTurnConfig(
            min_pause_commit_ms=self.min_pause_commit_ms,
            semantic_commit_threshold=self.semantic_commit_threshold,
            semantic_fast_pause_ms=self.semantic_fast_pause_ms,
            barge_in_grace_ms=self.barge_in_grace_ms,
            backchannel_max_speech_ms=self.backchannel_max_speech_ms,
            decision_ttl_ms=self.decision_ttl_ms,
        )


class SmartTurnEngine:
    """Upgraded Smart Turn decision engine with pluggable on-device EOT prediction.

    Preserves all ``LocalRuleTurnEngine`` safety invariants (echo suppression,
    barge-in grace, backchannel filtering, backlog protection) while consulting
    an ``EndOfTurnPredictor`` to prevent premature cut-offs during thinking pauses
    and accelerate commits on completed utterances.
    """

    def __init__(
        self,
        predictor: EndOfTurnPredictor | None = None,
        config: SmartTurnConfig | None = None,
    ) -> None:
        self.predictor: EndOfTurnPredictor = predictor or LinguisticEotPredictor()
        self.config = config or SmartTurnConfig()
        self._session_id: str | None = None
        self._round_id: str | None = None
        self._speech_active = False
        self._echo_likely = False
        self._speech_started_ms: int | None = None
        self._pause_started_ms: int | None = None
        self._last_speech_ms = 0
        self._last_vad_ms: int | None = None
        self._assistant_speaking = False
        self._tool_running = False
        self._transcript = ""
        self._transcript_final = False
        self._external_semantic_complete: float | None = None
        self._external_semantic_backchannel: float = 0.0
        self._audio_buffer = bytearray()
        self._audio_sample_rate = 16_000
        self.last_prediction: EotPrediction | None = None
        self._inference_latencies_ms: list[float] = []

    @property
    def inference_latencies_ms(self) -> tuple[float, ...]:
        return tuple(self._inference_latencies_ms)

    def begin_turn(self, session_id: str, round_id: str, *, now_ms: int) -> None:
        if not session_id.strip() or not round_id.strip():
            raise ValueError("session_id and round_id must be non-empty")
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        self._session_id = session_id
        self._round_id = round_id
        self._speech_active = False
        self._echo_likely = False
        self._speech_started_ms = None
        self._pause_started_ms = None
        self._last_speech_ms = 0
        self._last_vad_ms = now_ms
        self._transcript = ""
        self._transcript_final = False
        self._external_semantic_complete = None
        self._external_semantic_backchannel = 0.0
        self._audio_buffer.clear()
        self.last_prediction = None

    def on_audio(self, pcm: bytes, *, sample_rate: int = 16_000) -> None:
        """Append recent 16-bit PCM bytes for optional acoustic ONNX EOT models."""
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self._audio_sample_rate = sample_rate
        if not pcm:
            return
        self._audio_buffer.extend(pcm)
        overflow = len(self._audio_buffer) - self.config.max_audio_buffer_bytes
        if overflow > 0:
            del self._audio_buffer[:overflow]

    def on_vad(
        self,
        now_ms: int,
        *,
        speech_active: bool,
        echo_likely: bool = False,
    ) -> None:
        self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        if self._last_vad_ms is not None and now_ms < self._last_vad_ms:
            return
        self._echo_likely = echo_likely
        if speech_active:
            if not self._speech_active:
                self._speech_started_ms = now_ms
            self._speech_active = True
            self._pause_started_ms = None
            if self._speech_started_ms is not None:
                self._last_speech_ms = max(0, now_ms - self._speech_started_ms)
        else:
            if self._speech_active and self._speech_started_ms is not None:
                self._last_speech_ms = max(0, now_ms - self._speech_started_ms)
                self._pause_started_ms = now_ms
            self._speech_active = False
            self._speech_started_ms = None
        self._last_vad_ms = now_ms

    def on_transcript(
        self,
        now_ms: int,
        text: str,
        *,
        is_final: bool = False,
        revision: int | None = None,
    ) -> None:
        del revision
        self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        self._transcript = text.strip()
        self._transcript_final = is_final

    def on_semantic(
        self,
        now_ms: int,
        *,
        complete_probability: float,
        backchannel_probability: float = 0.0,
        clarification_probability: float = 0.0,
    ) -> None:
        del now_ms, clarification_probability
        self._require_turn()
        self._external_semantic_complete = complete_probability
        self._external_semantic_backchannel = backchannel_probability

    def on_assistant_state(
        self,
        now_ms: int,
        *,
        speaking: bool,
        tool_running: bool = False,
    ) -> None:
        del now_ms
        self._assistant_speaking = speaking
        self._tool_running = tool_running

    def evaluate(self, now_ms: int, *, input_backlogged: bool = False) -> TurnDirective:
        session_id, round_id = self._require_turn()
        if now_ms < 0:
            raise ValueError("now_ms must be non-negative")
        expires = now_ms + self.config.decision_ttl_ms
        engine_label = self.config.engine_name

        if input_backlogged:
            return TurnDirective(
                session_id=session_id,
                round_id=round_id,
                action=TurnAction.WAIT,
                reason="input_backlogged",
                decided_at_ms=now_ms,
                expires_at_ms=expires,
                engine=engine_label,
            )

        speech_ms = (
            max(0, now_ms - self._speech_started_ms)
            if self._speech_active and self._speech_started_ms is not None
            else self._last_speech_ms
        )
        pause_ms = max(0, now_ms - self._pause_started_ms) if self._pause_started_ms is not None else 0
        observation = EotObservation(
            transcript=self._transcript,
            is_final=self._transcript_final,
            pause_ms=pause_ms,
            speech_ms=speech_ms,
            assistant_speaking=self._assistant_speaking,
            tool_running=self._tool_running,
            echo_likely=self._echo_likely,
            audio_pcm=bytes(self._audio_buffer),
            sample_rate=self._audio_sample_rate,
        )
        prediction = self.predictor.predict(observation)
        self.last_prediction = prediction
        self._inference_latencies_ms.append(prediction.inference_ms)

        effective_complete = (
            self._external_semantic_complete
            if self._external_semantic_complete is not None
            else prediction.complete_probability
        )
        effective_backchannel = max(self._external_semantic_backchannel, prediction.backchannel_probability)
        normalized = self._transcript.lower().strip(" .,!?。，！？")

        if self._assistant_speaking:
            if self._echo_likely:
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.IGNORE,
                    reason="echo_likely_during_playback",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine=engine_label,
                )
            if (
                normalized in _DEFAULT_BACKCHANNELS or effective_backchannel >= 0.75
            ) and speech_ms <= self.config.backchannel_max_speech_ms:
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.BACKCHANNEL,
                    reason="eot_backchannel_during_playback",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine=engine_label,
                )
            if self._speech_active and speech_ms >= self.config.barge_in_grace_ms:
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.INTERRUPT,
                    reason="sustained_user_barge_in",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine=engine_label,
                )
            return TurnDirective(
                session_id=session_id,
                round_id=round_id,
                action=TurnAction.WAIT,
                reason="barge_in_grace_window",
                decided_at_ms=now_ms,
                expires_at_ms=expires,
                engine=engine_label,
            )

        if self._speech_active:
            return TurnDirective(
                session_id=session_id,
                round_id=round_id,
                action=TurnAction.WAIT,
                reason="user_speaking",
                decided_at_ms=now_ms,
                expires_at_ms=expires,
                engine=engine_label,
            )

        if self._transcript:
            if (
                prediction.incomplete_pause_probability >= self.config.incomplete_threshold
                and pause_ms < self.config.thinking_pause_grace_ms
            ):
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.WAIT,
                    reason="thinking_pause_hold",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine=engine_label,
                )
            if (
                effective_complete >= self.config.semantic_commit_threshold
                and pause_ms >= self.config.semantic_fast_pause_ms
            ):
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.COMMIT,
                    reason="eot_semantic_turn_complete",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine=engine_label,
                )
            if pause_ms >= self.config.min_pause_commit_ms:
                return TurnDirective(
                    session_id=session_id,
                    round_id=round_id,
                    action=TurnAction.COMMIT,
                    reason="acoustic_pause_threshold",
                    decided_at_ms=now_ms,
                    expires_at_ms=expires,
                    engine=engine_label,
                )

        return TurnDirective(
            session_id=session_id,
            round_id=round_id,
            action=TurnAction.WAIT,
            reason="awaiting_pause_or_transcript",
            decided_at_ms=now_ms,
            expires_at_ms=expires,
            engine=engine_label,
        )

    def _require_turn(self) -> tuple[str, str]:
        if self._session_id is None or self._round_id is None:
            raise RuntimeError("begin_turn(session_id, round_id, now_ms=...) must be called first")
        return self._session_id, self._round_id
