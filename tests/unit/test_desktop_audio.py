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
    assert [e["text"] for e in events if e["type"] == "final"] == [""]
    assert [e["type"] for e in events] == ["onset", "partial", "final", "onset"]


def test_echo_delay_double_talk_and_unrelated_speech():
    import numpy as np

    from open_voice_agent.desktop_echo import EchoFilter

    rng = np.random.default_rng(42)
    ref = rng.integers(-12000, 12000, 1536, dtype=np.int16)
    near = rng.integers(-1500, 1500, 512, dtype=np.int16)
    echo = ref[512 - 123 : 1024 - 123] // 2
    filt = EchoFilter()
    first = PcmFrame(0, ref[:512].tobytes())
    assert filt.clean(PcmFrame(0, near.tobytes()), first).data == near.tobytes()
    mixed = PcmFrame(1, (echo + near).tobytes())
    clean = filt.clean(mixed, PcmFrame(1, ref[512:1024].tobytes()))
    assert filt.matches == 1
    assert np.corrcoef(np.frombuffer(clean.data, dtype="<i2"), near)[0, 1] > 0.99


def test_paired_stream_fragmentation_and_echo_only():
    import numpy as np

    from open_voice_agent.desktop_echo import PairedInput

    stream = PairedInput(16000)
    ref = np.random.default_rng(2).integers(-5000, 5000, 2048, dtype=np.int16)
    raw = np.column_stack((ref, ref)).tobytes()
    frames = [frame for i in range(0, len(raw), 157) for frame in stream.push(raw[i : i + 157])]
    assert len(frames) == stream.echo.matches == 4
    assert all(frame.rms_dbfs < -90 for frame in frames)


def test_echo_library_absent_falls_back(monkeypatch, tmp_path):
    from open_voice_agent import desktop_aec

    monkeypatch.setattr(desktop_aec.sys, "prefix", str(tmp_path))
    assert desktop_aec.load_echo() is None
