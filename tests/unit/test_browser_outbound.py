import json
from pathlib import Path

from open_voice_agent.protocol import (
    AssistantCancelledMessage,
    AssistantMessage,
    AudioFrameMessage,
    ErrorMessage,
    FeatureStatus,
    LatencyMessage,
    LevelMessage,
    PcmFormat,
    PlaybackStateMessage,
    ReadyMessage,
    StoppedMessage,
    ToolCallMessage,
    ToolResultMessage,
    TranscriptMessage,
    VadEventMessage,
    VadFormat,
    session_event_to_browser_message,
)
from open_voice_agent.runtime import (
    AssistantTextEvent,
    SessionLifecycleEvent,
    SessionLifecycleState,
    ToolCallEvent,
    ToolResultEvent,
    TurnLatencyEvent,
)


def test_protocol_v1_all_outbound_messages_match_golden_payloads() -> None:
    messages = [
        ReadyMessage(
            input=PcmFormat(48_000, 1, 2),
            vad=VadFormat(16_000, 1, 512, 32),
            asr=FeatureStatus(True),
            llm=FeatureStatus(True),
            tts=FeatureStatus(True),
        ),
        LevelMessage(10, 320, 0.25, 0.9, -31.2, "idle"),
        VadEventMessage("speech_start", 160, 0.9, -20.0, -60.0, 0),
        TranscriptMessage(1, "你好", False, 320),
        AssistantMessage(1, "你", "你", False),
        AssistantCancelledMessage(1, "user_speech"),
        AudioFrameMessage(1, "f-1", "pcm_s16le", 24_000, 1, 2, 120, "AA=="),
        PlaybackStateMessage(1, 120, 120, 0, 1, 1, 0, "", False),
        LatencyMessage(1, {"speech_start": 0.0}, {"llm_ttft_ms": 250.5}, False),
        ErrorMessage("offline", stage="llm"),
        StoppedMessage(10, 320, 0.9),
    ]

    fixture = Path(__file__).parents[1] / "fixtures" / "browser_protocol_v1_server.json"
    assert [message.as_dict() for message in messages] == json.loads(
        fixture.read_text(encoding="utf-8")
    )


def test_protocol_error_golden_payload_remains_versioned() -> None:
    assert ErrorMessage(
        "unsupported protocol version: 2",
        code="unsupported_protocol_version",
        supported_versions=(1,),
    ).as_dict() == {
        "type": "error",
        "protocol_version": 1,
        "code": "unsupported_protocol_version",
        "message": "unsupported protocol version: 2",
        "supported_versions": [1],
    }


def test_typed_session_events_are_adapted_without_changing_protocol_v1() -> None:
    message = session_event_to_browser_message(
        TurnLatencyEvent(
            session_id="session-1",
            turn_id=2,
            round_id="round-2",
            milestones_ms={"speech_start": 0},
            durations_ms={"llm_ttft_ms": 12.5},
            interrupted=False,
        )
    )
    assert message == LatencyMessage(
        2,
        {"speech_start": 0.0},
        {"llm_ttft_ms": 12.5},
        False,
    )

    assert session_event_to_browser_message(
        AssistantTextEvent("session-1", 2, "round-2", "你", "你", False)
    ) == AssistantMessage(2, "你", "你", False)
    assert (
        session_event_to_browser_message(
            SessionLifecycleEvent("session-1", SessionLifecycleState.READY)
        )
        is None
    )


def test_ready_optional_capabilities_and_tool_event_adapters() -> None:
    ready = ReadyMessage(
        input=PcmFormat(48_000, 1, 2),
        vad=VadFormat(16_000, 1, 512, 32),
        asr=FeatureStatus(True),
        llm=FeatureStatus(True),
        tts=FeatureStatus(True),
        knowledge=FeatureStatus(True),
        memory=FeatureStatus(False),
        tools=("get_weather", "search_kb"),
    )
    payload = ready.as_dict()
    assert payload["knowledge"] == {"enabled": True}
    assert payload["memory"] == {"enabled": False}
    assert payload["tools"] == ["get_weather", "search_kb"]

    call_msg = session_event_to_browser_message(
        ToolCallEvent("session-1", 3, "round-3", "c-1", "get_weather", {"city": "北京"})
    )
    assert isinstance(call_msg, ToolCallMessage)
    assert call_msg.as_dict() == {
        "type": "tool_call",
        "turn_id": 3,
        "call_id": "c-1",
        "name": "get_weather",
        "arguments": {"city": "北京"},
    }

    res_msg = session_event_to_browser_message(
        ToolResultEvent("session-1", 3, "round-3", "c-1", "get_weather", "晴 2°C", False)
    )
    assert isinstance(res_msg, ToolResultMessage)
    assert res_msg.as_dict() == {
        "type": "tool_result",
        "turn_id": 3,
        "call_id": "c-1",
        "name": "get_weather",
        "output": "晴 2°C",
        "is_error": False,
    }
