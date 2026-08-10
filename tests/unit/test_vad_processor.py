import struct

from open_voice_agent.vad.frame import PcmFrame
from open_voice_agent.vad.processor import VadProcessor


class ScriptedModel:
    def __init__(self, probabilities: list[float]) -> None:
        self.probabilities = iter(probabilities)
        self.reset_count = 0

    def probability(self, frame: PcmFrame) -> float:
        return next(self.probabilities)

    def reset(self) -> None:
        self.reset_count += 1


def test_processor_composes_model_policy_and_reset() -> None:
    model = ScriptedModel([0.1])
    processor = VadProcessor(model)
    frame = PcmFrame(sequence=0, data=struct.pack("<512h", *([0] * 512)))

    probability, event = processor.process(frame)
    processor.reset()

    assert probability == 0.1
    assert event is None
    assert model.reset_count == 1
