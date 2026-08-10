import struct

import pytest

from open_voice_agent.vad.frame import PCM_FRAME_BYTES, PcmFrame


def pcm_frame(sequence: int = 0, amplitude: int = 0) -> PcmFrame:
    return PcmFrame(sequence=sequence, data=struct.pack("<512h", *([amplitude] * 512)))


def test_pcm_frame_contract_and_energy() -> None:
    silence = pcm_frame()
    loud = pcm_frame(amplitude=16_384)

    assert len(silence.data) == PCM_FRAME_BYTES
    assert silence.start_ms == 0
    assert silence.rms_dbfs == -120.0
    assert loud.rms_dbfs == pytest.approx(-6.02, abs=0.01)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sequence": -1}, "sequence"),
        ({"sample_rate": 8_000}, "sample_rate"),
        ({"channels": 2}, "channels"),
        ({"sample_width": 1}, "sample_width"),
        ({"data": b"short"}, "data"),
    ],
)
def test_pcm_frame_rejects_noncanonical_input(kwargs: dict[str, object], message: str) -> None:
    values: dict[str, object] = {"sequence": 0, "data": bytes(PCM_FRAME_BYTES)}
    values.update(kwargs)
    with pytest.raises(ValueError, match=message):
        PcmFrame(**values)  # type: ignore[arg-type]
