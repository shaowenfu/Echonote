import pytest

from echonote.transcriber import apply_wake_word, is_hallucination


@pytest.mark.parametrize(
    "text",
    ["谢谢观看", "谢谢观看！", "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目", "字幕由Amara.org社区提供",
     "Thanks for watching!", "Thank you.", " you ", "。", "", "嗯。"],
)
def test_hallucinations_are_rejected(text):
    assert is_hallucination(text)


@pytest.mark.parametrize("text", ["明天给客户回电话", "谢谢你帮我订了会议室", "Thank you for the notes on chapter two"])
def test_real_sentences_pass(text):
    assert not is_hallucination(text)


def test_prompt_echo_is_rejected():
    prompt = "以下是普通话的句子，使用简体中文和标点符号。"
    assert is_hallucination("以下是普通话的句子,使用简体中文和标点符号", prompt)


def test_wake_word():
    assert apply_wake_word("买牛奶", "") == "买牛奶"
    assert apply_wake_word("记一下，买牛奶。", "记一下") == "买牛奶。"
    assert apply_wake_word("记一下买牛奶", "记一下") == "买牛奶"
    assert apply_wake_word("今天天气不错", "记一下") is None
    assert apply_wake_word("记一下。", "记一下") is None
