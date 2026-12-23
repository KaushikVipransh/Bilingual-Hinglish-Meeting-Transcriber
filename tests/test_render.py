from sabha.render import minutes_markdown, segments_table
from sabha.schema import ActionItem, Minutes, Segment


def test_segments_table_rows_have_time_speaker_text():
    segs = [Segment(id=0, start=75.4, end=80, speaker="SPEAKER_01", text="Theek hai")]
    assert segments_table(segs) == [["01:15", "SPEAKER_01", "Theek hai"]]


def test_empty_minutes_say_none_recorded_under_each_list():
    md = minutes_markdown(Minutes(language="en", summary="Quick catch-up."))
    assert "Quick catch-up." in md
    for heading in ("## Decisions", "## Action items", "## Open questions"):
        section = md.split(heading, 1)[1].split("##", 1)[0]
        assert "None recorded." in section


def test_missing_owner_and_deadline_show_not_stated():
    m = Minutes(language="en", summary="s", action_items=[ActionItem(task="Book the hall")])
    md = minutes_markdown(m)
    assert "Book the hall" in md
    assert md.count("not stated") == 2


def test_minutes_state_their_language():
    md = minutes_markdown(Minutes(language="sa", summary="s"))
    assert "Sanskrit" in md.split("## Summary")[0]


def test_action_items_show_when_they_were_said():
    segs = [
        Segment(id=0, start=5, end=8, text="a"),
        Segment(id=3, start=125, end=130, text="b"),
    ]
    m = Minutes(language="en", summary="s", action_items=[ActionItem(task="Book the hall", segment_ids=[3, 0])])
    assert "said at 00:05, 02:05" in minutes_markdown(m, segs)


def test_same_time_is_shown_once():
    segs = [Segment(id=0, start=5.2, end=6, text="a"), Segment(id=1, start=5.8, end=7, text="b")]
    m = Minutes(language="en", summary="s", action_items=[ActionItem(task="t", segment_ids=[0, 1])])
    assert "said at 00:05)" in minutes_markdown(m, segs)
