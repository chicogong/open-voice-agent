import pytest

from open_voice_agent.protocol import (
    PROTOCOL_VERSION,
    BrowserProtocolError,
    HelloMessage,
    PlaybackAckMessage,
    PlaybackStartedMessage,
    StopMessage,
    parse_control_message,
    parse_hello_message,
)


def test_protocol_v1_hello_has_a_golden_typed_representation() -> None:
    message = parse_hello_message(
        {
            "type": "hello",
            "protocol_version": 1,
            "sample_rate": 48_000,
            "channels": 1,
            "sample_width": 2,
        }
    )

    assert message == HelloMessage(
        protocol_version=PROTOCOL_VERSION,
        sample_rate=48_000,
        channels=1,
        sample_width=2,
    )


@pytest.mark.parametrize("version", [None, 0, 2, True, "1"])
def test_protocol_rejects_missing_or_unsupported_version(version: object) -> None:
    with pytest.raises(BrowserProtocolError) as raised:
        parse_hello_message(
            {
                "type": "hello",
                "protocol_version": version,
                "sample_rate": 48_000,
                "channels": 1,
                "sample_width": 2,
            }
        )

    assert raised.value.as_message() == {
        "type": "error",
        "protocol_version": 1,
        "code": "unsupported_protocol_version",
        "message": f"unsupported protocol version: {version!r}",
        "supported_versions": [1],
    }


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sample_rate": 1}, "sample_rate must be between"),
        ({"sample_rate": True}, "sample_rate must be an integer"),
        ({"channels": 3}, "channels must be 1 or 2"),
        ({"sample_width": 4}, "only little-endian PCM16"),
    ],
)
def test_protocol_rejects_invalid_audio_format(changes: dict[str, object], message: str) -> None:
    payload: dict[str, object] = {
        "type": "hello",
        "protocol_version": 1,
        "sample_rate": 16_000,
        "channels": 1,
        "sample_width": 2,
    }
    payload.update(changes)

    with pytest.raises(BrowserProtocolError, match=message):
        parse_hello_message(payload)


def test_protocol_parses_all_v1_control_messages() -> None:
    assert parse_control_message({"type": "stop"}) == StopMessage()
    assert parse_control_message({"type": "playback_started", "turn_id": 3, "frame_id": "f-1"}) == (
        PlaybackStartedMessage(turn_id=3, frame_id="f-1")
    )
    assert parse_control_message({"type": "playback_ack", "turn_id": 3, "frame_id": "f-1"}) == (
        PlaybackAckMessage(turn_id=3, frame_id="f-1")
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "unknown"},
        {"type": "playback_ack", "turn_id": True, "frame_id": "f-1"},
        {"type": "playback_ack", "turn_id": 1, "frame_id": ""},
    ],
)
def test_protocol_rejects_invalid_controls(payload: dict[str, object]) -> None:
    with pytest.raises(BrowserProtocolError) as raised:
        parse_control_message(payload)
    assert raised.value.as_message()["protocol_version"] == PROTOCOL_VERSION
