import pytest

from open_voice_agent.desktop_guide import parse_reply


def test_desktop_grounding_and_abstention() -> None:
    assert parse_reply('{"point_2d":[0,1000],"answer":"Here"}') == {"answer": "Here", "x": 0, "y": 1000, "label": ""}
    assert parse_reply('{"point_2d":null,"answer":"Which one?"}') == {"answer": "Which one?"}


@pytest.mark.parametrize("point", ["[true,0]", "[1.2,1]", "[-1,2]", "[1,1001]", "[1]", '"x"'])
def test_invalid_grounding_fails_closed(point: str) -> None:
    with pytest.raises(ValueError):
        parse_reply('{"answer":"test","point_2d":' + point + "}")


def test_desktop_session_sends_one_image_and_closes_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import json

    from open_voice_agent import desktop_guide

    seen = []
    closed = []
    factory = desktop_guide.OpenAICompatibleLlm

    async def stream(url, headers, body, timeout_s):
        seen.append(body["messages"][-1]["content"])
        chunk = {"choices": [{"delta": {"content": '{"answer":"look","point_2d":[320,80]}'}}]}
        yield f"data: {json.dumps(chunk)}\n".encode()
        yield b"data: [DONE]\n"

    class Model(factory):
        async def aclose(self):
            closed.append(True)
            await super().aclose()

    monkeypatch.setenv("OVA_GUIDE_URL", "http://localhost:8800/v1")
    monkeypatch.setenv("OVA_GUIDE_MODEL", "guide")
    monkeypatch.setattr(desktop_guide, "OpenAICompatibleLlm", lambda **kwargs: Model(line_transport=stream, **kwargs))
    reply = asyncio.run(desktop_guide.guide({"image": "AAAA", "question": "Where?", "previous": "Export"}))
    assert reply["x"] == 320
    assert closed == [True]
    assert len(seen) == 1 and len(seen[0]) == 2
    assert json.loads(seen[0][0]["text"]) == {"previous": "Export", "question": "Where?"}
    assert seen[0][1]["image_url"]["url"] == "data:image/jpeg;base64,AAAA"


def test_short_location_response() -> None:
    from open_voice_agent.desktop_guide import parse_point

    assert parse_point('{"point_2d":[50,410],"label":"Export"}')["y"] == 410
    assert "x" not in parse_point('{"point_2d":null}')
    for payload in ['{"point_2d":[-1,20]}', "{}", '{"point_2d":[true, 99]}']:
        with pytest.raises(ValueError):
            parse_point(payload)
