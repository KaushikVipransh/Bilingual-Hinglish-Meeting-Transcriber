import gradio as gr

from app import build_app


class Fake:
    def transcribe(self, audio):
        return []

    def complete(self, *a, **k):
        return "{}"


def test_build_app_returns_gradio_blocks():
    assert isinstance(build_app(Fake(), Fake()), gr.Blocks)


def test_regenerate_rewrites_minutes_from_saved_transcript_without_asr():
    from app import regenerate_minutes
    from sabha.schema import Segment

    class LLM:
        def complete(self, *a, **k):
            return '{"summary": "Budget review.", "decisions": [], "action_items": [], "open_questions": []}'

    segs = [Segment(id=0, start=0, end=1, text="Budget dekh lete hain")]
    assert "Budget review." in regenerate_minutes(segs, "hinglish", LLM())


def test_regenerated_minutes_show_when_each_action_item_was_said():
    from app import regenerate_minutes
    from sabha.schema import Segment

    class LLM:
        def complete(self, *a, **k):
            return (
                '{"summary": "s", "decisions": [], "open_questions": [], "action_items": '
                '[{"task": "Send report", "owner": null, "deadline": null, "segment_ids": [1]}]}'
            )

    segs = [Segment(id=0, start=0, end=1, text="a"), Segment(id=1, start=65, end=70, text="report bhejo")]
    assert "said at 01:05" in regenerate_minutes(segs, "en", LLM())


def test_regenerate_without_a_transcript_does_nothing():
    from app import regenerate_minutes

    class MustNotBeCalled:
        def complete(self, *a, **k):
            raise AssertionError("LLM called with no transcript")

    assert regenerate_minutes(None, "sa", MustNotBeCalled()) == ""


def test_transcript_note_says_one_speaker_only_when_speakers_are_off():
    from app import transcript_note

    assert "SPEAKER_00" in transcript_note(speakers=False)
    on = transcript_note(speakers=True)
    assert "SPEAKER_00 for now" not in on and "speaker" in on.lower()
    assert "Groq" in on and "not stored" in on  # the privacy notice stays


def test_app_transcriber_uses_speakers_when_pyannote_loads_and_falls_back_when_it_does_not():
    from app import app_transcriber
    from sabha.asr import WhisperTranscriber
    from sabha.diarize import SpeakerTranscriber

    with_speakers = app_transcriber({}, pyannote_loads=lambda: True)
    assert isinstance(with_speakers, SpeakerTranscriber) and isinstance(with_speakers.asr, WhisperTranscriber)
    assert isinstance(app_transcriber({}, pyannote_loads=lambda: False), WhisperTranscriber)
    assert isinstance(app_transcriber({"SABHA_DIARIZATION_MODEL": "none"}, pyannote_loads=lambda: True), WhisperTranscriber)
