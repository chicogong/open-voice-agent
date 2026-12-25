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
