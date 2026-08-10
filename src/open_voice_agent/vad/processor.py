"""Composition of a probability model and endpoint policy."""

from __future__ import annotations

from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.model import VadProbabilityModel
from open_voice_agent.vad.policy import AdaptiveVadPolicy, VadEndpointPolicy, VadEvent


class VadProcessor:
    def __init__(self, model: VadProbabilityModel, policy: VadEndpointPolicy | None = None) -> None:
        self.model = model
        self.policy = policy or AdaptiveVadPolicy()

    def process(self, frame: PcmFrame) -> tuple[float, VadEvent | None]:
        probability = self.model.probability(frame)
        return probability, self.policy.process(frame, probability)

    def reset(self) -> None:
        self.model.reset()
        self.policy.reset()
