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


def test_regenerate_without_a_transcript_does_nothing():
    from app import regenerate_minutes

    class MustNotBeCalled:
        def complete(self, *a, **k):
            raise AssertionError("LLM called with no transcript")

    assert regenerate_minutes(None, "sa", MustNotBeCalled()) == ""
