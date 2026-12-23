import json

import pytest

from sabha.llm import LLMError
from sabha.minutes import PIECE_CHARS, format_transcript, generate_minutes, parse_minutes, split_segments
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


def _long_meeting(n=40):
    # each line is about 400 characters, so 40 lines need several pieces
    return [
        Segment(id=i, start=i * 20.0, end=i * 20.0 + 15, speaker=f"SPEAKER_0{i % 2}", text=f"line {i} " + "baat " * 75)
        for i in range(n)
    ]


def _reply(ids, task="Send report", summary="Part."):
    return json.dumps(
        {
            "summary": summary,
            "decisions": [],
            "action_items": [{"task": task, "owner": None, "deadline": None, "segment_ids": ids}],
            "open_questions": [],
        }
    )


def test_split_keeps_every_line_once_in_order_and_pieces_fit():
    segs = _long_meeting()
    pieces = split_segments(segs, PIECE_CHARS)
    assert len(pieces) > 1
    assert [s.id for p in pieces for s in p] == [s.id for s in segs]
    assert all(len(format_transcript(p)) <= PIECE_CHARS for p in pieces)


def test_split_puts_an_overlong_line_alone_rather_than_failing():
    segs = [Segment(id=0, start=0, end=1, text="x" * (PIECE_CHARS + 5)), *SEGS[1:]]
    assert [[s.id for s in p] for p in split_segments(segs, PIECE_CHARS)] == [[0], [1]]


def test_short_meeting_is_one_request():
    llm = FakeLLM([GOOD])
    generate_minutes(SEGS, llm, language="en")
    assert len(llm.calls) == 1


def test_long_meeting_is_summarised_in_pieces_then_merged():
    segs = _long_meeting()
    pieces = split_segments(segs, PIECE_CHARS)
    piece_replies = [_reply([p[0].id], task=f"Task {k}") for k, p in enumerate(pieces)]
    merged = _reply([pieces[0][0].id, pieces[-1][0].id], summary="Whole meeting.")
    llm = FakeLLM(piece_replies + [merged])
    m = generate_minutes(segs, llm, language="en")
    assert len(llm.calls) == len(pieces) + 1
    # each piece request carries only its own lines
    assert f"[{pieces[1][0].id}]" in llm.calls[1][1] and f"[{pieces[0][0].id}]" not in llm.calls[1][1]
    # the merge request sees the piece minutes, not the transcript
    merge_system, merge_user = llm.calls[-1]
    assert "Task 0" in merge_user and "baat baat" not in merge_user
    assert "English" in merge_system
    assert m.summary == "Whole meeting."
    assert m.action_items[0].segment_ids == [pieces[0][0].id, pieces[-1][0].id]


def test_merge_may_only_cite_lines_of_the_meeting():
    segs = _long_meeting()
    pieces = split_segments(segs, PIECE_CHARS)
    llm = FakeLLM([_reply([p[0].id]) for p in pieces] + [_reply([999, 3])])
    m = generate_minutes(segs, llm, language="en")
    assert m.action_items[0].segment_ids == [3]


def test_action_item_pointing_to_no_real_line_is_dropped():
    reply = json.dumps(
        {
            "summary": "s",
            "decisions": [],
            "action_items": [
                {"task": "Grounded", "owner": None, "deadline": None, "segment_ids": [1]},
                {"task": "Made up", "owner": None, "deadline": None, "segment_ids": [42]},
                {"task": "No ids", "owner": None, "deadline": None, "segment_ids": []},
            ],
            "open_questions": [],
        }
    )
    m = generate_minutes(SEGS, FakeLLM([reply]), language="en")
    assert [a.task for a in m.action_items] == ["Grounded"]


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


def test_hindi_minutes_with_english_tasks_are_retried():
    half = json.dumps(
        {
            "summary": "बैठक में बजट पर चर्चा हुई।",
            "decisions": ["The budget was approved for the next quarter"],
            "action_items": [{"task": "Send the final report to the client", "owner": None, "deadline": None, "segment_ids": [1]}],
            "open_questions": [],
        },
        ensure_ascii=False,
    )
    llm = FakeLLM([half, SANSKRIT])
    generate_minutes(SEGS, llm, language="hi")
    assert len(llm.calls) == 2
    assert "task" in llm.calls[1][1]


def test_partly_translated_minutes_are_kept_after_the_retry():
    half = SANSKRIT.replace('"decisions": []', '"decisions": ["The budget was approved for the next quarter"]')
    m = generate_minutes(SEGS, FakeLLM([half, half]), language="sa")
    assert m.decisions == ["The budget was approved for the next quarter"]


def test_merge_prompt_asks_to_translate_the_english_parts():
    segs = _long_meeting()
    pieces = split_segments(segs, PIECE_CHARS)
    llm = FakeLLM([_reply([p[0].id]) for p in pieces] + [SANSKRIT])
    generate_minutes(segs, llm, language="sa")
    assert "translate" in llm.calls[-1][0].lower()


def test_line_ids_given_as_strings_are_read_as_numbers():
    m = parse_minutes(GOOD.replace("[1]", '["1", "x"]'), "en", valid_ids={0, 1})
    assert m.action_items[0].segment_ids == [1]


def test_a_single_line_id_without_a_list_is_accepted():
    m = parse_minutes(GOOD.replace("[1]", "1"), "en", valid_ids={0, 1})
    assert m.action_items[0].segment_ids == [1]


HINDI_AS_SANSKRIT = json.dumps(
    {
        "summary": "बैठक में बजट पर चर्चा हुई और रिपोर्ट भेजने का निर्णय किया गया।",
        "decisions": ["बजट को अगली तिमाही के लिए मंजूरी दी गई"],
        "action_items": [{"task": "शुक्रवार तक रिपोर्ट भेजना है", "owner": "SPEAKER_01", "deadline": "शुक्रवार", "segment_ids": [1]}],
        "open_questions": [],
    },
    ensure_ascii=False,
)


def test_hindi_word_share_tells_sanskrit_from_hindi():
    from sabha.minutes import hindi_word_share

    assert hindi_word_share("सभायां बजट-विषये निर्णयः कृतः। प्रतिवेदनं शुक्रवासरे प्रेषयिष्यति।") < 0.05
    assert hindi_word_share("बैठक में बजट पर चर्चा हुई और रिपोर्ट भेजने का निर्णय किया गया।") > 0.25
    assert hindi_word_share("Budget approved") == 0


def test_sanskrit_prompts_say_not_hindi():
    llm = FakeLLM([SANSKRIT])
    generate_minutes(SEGS, llm, language="sa")
    assert "not Hindi" in llm.calls[0][0]
    segs = _long_meeting()
    llm = FakeLLM([_reply([p[0].id]) for p in split_segments(segs, PIECE_CHARS)] + [SANSKRIT])
    generate_minutes(segs, llm, language="sa")
    assert "not Hindi" in llm.calls[-1][0]
    assert "not Hindi" not in llm.calls[0][0]  # the English pieces need no Sanskrit rule


def test_hindi_reply_for_sanskrit_is_retried_with_a_reminder():
    llm = FakeLLM([HINDI_AS_SANSKRIT, SANSKRIT])
    m = generate_minutes(SEGS, llm, language="sa")
    assert m.summary.startswith("सभायां")
    assert len(llm.calls) == 2
    assert "Hindi" in llm.calls[1][1]


def test_model_that_keeps_writing_hindi_for_sanskrit_gives_clear_error():
    with pytest.raises(LLMError, match="Hindi instead of Sanskrit"):
        generate_minutes(SEGS, FakeLLM([HINDI_AS_SANSKRIT, HINDI_AS_SANSKRIT]), language="sa")


def test_hindi_minutes_are_not_rejected_as_hindi():
    llm = FakeLLM([HINDI_AS_SANSKRIT])
    generate_minutes(SEGS, llm, language="hi")
    assert len(llm.calls) == 1
