import pytest
from pydantic import ValidationError

from sabha.schema import ActionItem, Minutes, Segment


def test_segment_holds_timing_speaker_and_text():
    seg = Segment(id=0, start=1.5, end=4.0, speaker="SPEAKER_01", text="budget pe baat karte hain")
    assert seg.end - seg.start == 2.5
    assert seg.speaker == "SPEAKER_01"


def test_segment_speaker_defaults_to_speaker_00():
    assert Segment(id=0, start=0, end=1, text="hi").speaker == "SPEAKER_00"


def test_segment_rejects_end_before_start():
    with pytest.raises(ValidationError):
        Segment(id=0, start=5.0, end=4.0, text="x")


def test_action_item_owner_and_deadline_default_to_none():
    item = ActionItem(task="Send the report")
    assert item.owner is None
    assert item.deadline is None
    assert item.segment_ids == []


def test_minutes_rejects_unknown_language():
    with pytest.raises(ValidationError):
        Minutes(language="fr", summary="x")


def test_minutes_lists_default_to_empty():
    m = Minutes(language="hinglish", summary="Short sync.")
    assert m.decisions == [] and m.action_items == [] and m.open_questions == []
