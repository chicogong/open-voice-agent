import pytest

from open_voice_agent.tts.sentences import SentenceBuffer, normalize_speakable_text


def test_sentence_buffer_emits_boundaries_and_flushes_tail() -> None:
    buffer = SentenceBuffer()

    assert buffer.push("你好，") == ()
    assert buffer.push("世界。第二句") == ("你好，世界。",)
    assert buffer.push("还没有结束") == ()
    assert buffer.flush() == "第二句还没有结束"
    assert buffer.flush() is None


def test_sentence_buffer_splits_long_text_at_natural_boundary() -> None:
    buffer = SentenceBuffer(max_chars=10)

    assert buffer.push("一二三四五六，七八九十十一") == ("一二三四五六，",)
    assert buffer.flush() == "七八九十十一"

    hard = SentenceBuffer(max_chars=5)
    assert hard.push("一二三四五六") == ("一二三四五",)


def test_sentence_buffer_rejects_invalid_limit() -> None:
    with pytest.raises(ValueError, match="positive"):
        SentenceBuffer(max_chars=0)


def test_speakable_text_removes_emoji_but_keeps_language_and_math() -> None:
    assert normalize_speakable_text("你好呀 👋，随时 ready！2 + 2 = 4") == "你好呀，随时 ready！2 + 2 = 4"
    assert normalize_speakable_text("只有 emoji 🚀✨") == "只有 emoji"
