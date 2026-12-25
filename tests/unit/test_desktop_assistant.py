from pathlib import Path

import pytest

from open_voice_agent.desktop_assistant import answer, passages


def test_selected_document_only(tmp_path: Path) -> None:
    file = tmp_path / "one.md"
    file.write_text("月球任务采用雪松引擎。")
    (tmp_path / "other.md").write_text("不要读取这个文件。")
    assert passages(file, "月球任务") == ["月球任务采用雪松引擎。"]
    assert not passages(file, "潜水艇")
    assert "没找到" in answer("潜水艇", [], str(file))
    with pytest.raises(ValueError):
        passages(tmp_path, "月球任务")
    file.write_bytes(b"x" * 512001)
    with pytest.raises(ValueError):
        passages(file, "example")


def test_instruction_selection_is_bounded() -> None:
    from open_voice_agent.desktop_assistant import skill_for

    assert "感受" in skill_for("陪我聊聊")
    assert "第一步" in skill_for("帮我规划搬家")
    assert skill_for("../../untrusted/SKILL.md") == ""


def test_stream_yields_before_done_and_fails_closed_on_truncation() -> None:
    from open_voice_agent.desktop_assistant import read_deltas

    stream = read_deltas(iter([b'{"message":{"content":"one"}}', b'{"message":{"content":"two"},"done":true}']))
    assert next(stream) == "one"
    assert list(stream) == ["two"]
    with pytest.raises(EOFError):
        list(read_deltas(iter([b'{"message":{"content":"partial"}}'])))
    with pytest.raises(ValueError):
        list(read_deltas(iter([b'{"error":"failed"}'])))


def test_warmup_uses_chat_prefix_and_real_question_stays_plain() -> None:
    import json
    from io import BytesIO
    from unittest.mock import patch

    from open_voice_agent.desktop_assistant import stream_answer

    with patch("open_voice_agent.desktop_assistant.build_opener") as opener:
        send = opener.return_value.open
        send.side_effect = [BytesIO(b'{"done":true}'), BytesIO(b'{"done":true}')]
        list(stream_answer("你好", [], warm=True))
        list(stream_answer("为什么天空是蓝色的", [["上一句", "回答"]]))
        warm, actual = [json.loads(call.args[0].data) for call in send.call_args_list]
        assert warm["messages"][0] == actual["messages"][0]
        assert len(warm["messages"]) == 2
        assert warm["options"]["num_predict"] == 1
        assert actual["options"]["num_predict"] == 140
        assert actual["messages"][-1]["content"] == "为什么天空是蓝色的"
