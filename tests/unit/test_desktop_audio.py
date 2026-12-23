import itertools

from open_voice_agent.asr.model import TranscriptUpdate
from open_voice_agent.desktop_audio import DuplexInput
from open_voice_agent.vad import AdaptiveVadConfig, AdaptiveVadPolicy, PcmFrame, VadProcessor


class Scores:
    def __init__(self, scores):
        self.scores = iter(scores)

    def probability(self, frame):
        return next(self.scores)

    def reset(self):
        pass


class Decoder:
    def __init__(self):
        self.frames = []
        self.turns = []

    def accept(self, frame):
        self.frames.append(frame.sequence)
        if len(self.frames) == 4:
            return TranscriptUpdate("设", False)

    def finish(self):
        return TranscriptUpdate("设置", True)

    def reset(self):
        self.turns.append(self.frames)
        self.frames = []


def run(scores):
    decoder = Decoder()
    policy = AdaptiveVadPolicy(
        AdaptiveVadConfig(start_window_ms=64, pre_roll_ms=96, end_silence_ms=64, min_speech_ms=64, min_snr_db=None)
    )
    duplex = DuplexInput(VadProcessor(Scores(scores), policy), decoder)
    events = [event for i in range(len(scores)) for event in duplex.accept(PcmFrame(i, bytes(1024)))]
    return decoder.turns, events


def test_onset_precedes_transcript_and_preroll_is_not_duplicated():
    turns, events = run(([0, 0, 1, 1, 1, 0, 0]) * 2)
    assert turns == [list(range(1, 7)), list(range(8, 14))]
    assert [e["type"] for e in events] == ["onset", "partial", "final"] * 2
    assert events[0]["at"] == 128


def test_noise_does_not_interrupt_and_unbounded_speech_releases_decoder():
    assert run([0, 1, 0, 0, 1, 0]) == ([], [])
    turns, events = run(list(itertools.repeat(1, 630)))
    assert len(turns) == 1
    assert [e["type"] for e in events] == ["onset", "partial", "final", "onset"]
