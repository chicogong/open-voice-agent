"""Exercise the streaming adapter without downloading model weights."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from open_voice_agent.vad.frame import PCM_SAMPLES_PER_FRAME, PcmFrame
from open_voice_agent.vad.silero import SileroVadOnnx

np = pytest.importorskip("numpy")


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Mock:
    model = Mock()
    runtime = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=Mock(return_value=model))
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    return model


def test_silero_preserves_tail_and_state_until_reset(session: Mock) -> None:
    vad = SileroVadOnnx(Path("test.onnx"))
    state = np.ones((2, 1, 128), dtype=np.float32)
    session.run.return_value = np.array([[0.75]]), state
    samples = np.arange(PCM_SAMPLES_PER_FRAME, dtype="<i2") - 256
    assert vad.probability(PcmFrame(0, samples.tobytes())) == 0.75
    first = session.run.call_args.args[1]
    assert first["sr"].item() == 16_000
    assert first["input"].shape == (1, 64 + PCM_SAMPLES_PER_FRAME)
    np.testing.assert_array_equal(first["input"][0, :64], 0)
    np.testing.assert_array_equal(first["input"][0, 64:], samples / 32768.0)
    np.testing.assert_array_equal(first["state"], np.zeros_like(state))

    silence = PcmFrame(1, bytes(samples.nbytes))
    vad.probability(silence)
    second = session.run.call_args.args[1]
    np.testing.assert_array_equal(second["input"][0, :64], samples[-64:] / 32768.0)
    np.testing.assert_array_equal(second["state"], state)

    vad.probability(PcmFrame(2, samples.tobytes()))
    vad.reset()
    vad.probability(silence)
    restarted = session.run.call_args.args[1]
    np.testing.assert_array_equal(restarted["input"], 0)
    np.testing.assert_array_equal(restarted["state"], 0)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_silero_rejects_invalid_probabilities(session: Mock, value: float) -> None:
    vad = SileroVadOnnx(Path("test.onnx"))
    session.run.return_value = np.array([value]), np.zeros((2, 1, 128))
    with pytest.raises(RuntimeError, match="invalid probability"):
        vad.probability(PcmFrame(0, bytes(2 * PCM_SAMPLES_PER_FRAME)))
