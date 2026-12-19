import pytest

from sabha.script import normalize_text


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Open the File, please!", "open the file please"),
        ("यह ठीक है। अगला", "यह ठीक है अगला"),
        ("gnu/लिनक्स", "gnu लिनक्स"),
        ("दायाँclick करें", "दायाँ click करें"),
        ("फ़ाइल", "फाइल"),  # nukta written as a separate mark
        ("\u095e\u093e\u0907\u0932", "फाइल"),  # nukta inside a single character
        ("क्\u200dया", "क्या"),  # invisible joiner
        ("२०२६ में 5 लोग", "2026 में 5 लोग"),
        ("don't", "dont"),
        ("  बहुत   जगह ", "बहुत जगह"),
        ("* : --", ""),
    ],
)
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected
