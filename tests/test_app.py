import gradio as gr

from app import build_app


class Fake:
    def transcribe(self, audio):
        return []

    def complete(self, *a, **k):
        return "{}"


def test_build_app_returns_gradio_blocks():
    assert isinstance(build_app(Fake(), Fake()), gr.Blocks)
