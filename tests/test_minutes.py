import json

import pytest

from sabha.llm import LLMError
from sabha.minutes import MAX_TRANSCRIPT_CHARS, format_transcript, generate_minutes, parse_minutes
from sabha.schema import Segment

SEGS = [
    Segment(id=0, start=0.0, end=4.2, speaker="SPEAKER_00", text="Chalo budget finalize karte hain."),
    Segment(id=1, start=65.0, end=70.0, speaker="SPEAKER_01", text="Main Friday tak report bhej dunga."),
]

GOOD = json.dumps(
    {
        "summary": "Budget finalised.",
        "decisions": ["Budget approved"],
        "action_items": [{"task": "Send report", "owner": "SPEAKER_01", "deadline": "Friday", "segment_ids": [1]}],
        "open_questions": [],
    }
)


SANSKRIT = json.dumps(
    {"summary": "सभायां बजट-विषये निर्णयः कृतः।", "decisions": [], "action_items": [], "open_questions": []},
    ensure_ascii=False,
)


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user, json_mode=True):
        self.calls.append((system, user))
        return self.replies.pop(0)


def test_format_transcript_numbers_lines_with_speaker_and_time():
    assert format_transcript(SEGS) == (
        "[0] SPEAKER_00 (00:00): Chalo budget finalize karte hain.\n"
        "[1] SPEAKER_01 (01:05): Main Friday tak report bhej dunga."
    )


def test_parse_drops_segment_ids_that_do_not_exist():
    text = GOOD.replace("[1]", "[1, 7]")
    m = parse_minutes(text, "en", valid_ids={0, 1})
    assert m.action_items[0].segment_ids == [1]


def test_parse_accepts_meeting_with_nothing_decided():
    m = parse_minutes('{"summary": "Casual chat.", "decisions": [], "action_items": [], "open_questions": []}', "en", {0})
    assert m.decisions == [] and m.action_items == []


def test_parse_strips_markdown_code_fences():
    m = parse_minutes("```json\n" + GOOD + "\n```", "hinglish", {0, 1})
    assert m.language == "hinglish"
    assert m.summary == "Budget finalised."


def test_generate_retries_once_after_malformed_json():
    llm = FakeLLM(["not json at all", GOOD])
    m = generate_minutes(SEGS, llm, language="en")
    assert m.decisions == ["Budget approved"]
    assert len(llm.calls) == 2


def test_generate_gives_up_after_two_malformed_replies():
    with pytest.raises(LLMError, match="could not be read"):
        generate_minutes(SEGS, FakeLLM(["{bad", "{still bad"]), language="en")


def test_overlong_transcript_is_refused_with_clear_message():
    long = [Segment(id=0, start=0, end=1, text="x" * (MAX_TRANSCRIPT_CHARS + 1))]
    with pytest.raises(LLMError, match="too long"):
        generate_minutes(long, FakeLLM([GOOD]), language="en")


def test_prompt_names_target_language_and_forbids_inventing_items():
    llm = FakeLLM([SANSKRIT])  # any Devanagari reply satisfies the script check
    generate_minutes(SEGS, llm, language="hi")
    system, user = llm.calls[0]
    assert "Devanagari" in system
    assert "empty list" in system
    assert "[1] SPEAKER_01" in user




def test_english_reply_for_sanskrit_is_retried_with_a_reminder():
    llm = FakeLLM([GOOD, SANSKRIT])
    m = generate_minutes(SEGS, llm, language="sa")
    assert m.summary.startswith("सभायां")
    assert len(llm.calls) == 2
    assert "Devanagari" in llm.calls[1][1]


def test_model_that_keeps_replying_in_english_gives_clear_error():
    with pytest.raises(LLMError, match="Sanskrit"):
        generate_minutes(SEGS, FakeLLM([GOOD, GOOD]), language="sa")


def test_english_minutes_are_not_checked_for_devanagari():
    llm = FakeLLM([GOOD])
    generate_minutes(SEGS, llm, language="en")
    assert len(llm.calls) == 1
