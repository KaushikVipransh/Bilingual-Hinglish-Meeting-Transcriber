"""Sabha web app (Gradio). Run locally with: python app.py"""

import gradio as gr

from sabha.audio import AudioError
from sabha.llm import LLMError
from sabha.minutes import generate_minutes
from sabha.pipeline import run
from sabha.render import minutes_markdown, segments_table

LANGUAGES = [
    ("English", "en"),
    ("Hinglish (Roman script)", "hinglish"),
    ("Hindi (Devanagari)", "hi"),
    ("Sanskrit (beta)", "sa"),
]


def regenerate_minutes(segments, language, llm) -> str:
    """Rewrite the minutes from an existing transcript, e.g. after the language is changed."""
    if not segments:
        return ""
    try:
        return minutes_markdown(generate_minutes(segments, llm, language=language))
    except LLMError as exc:
        raise gr.Error(str(exc))


def build_app(transcriber, llm) -> gr.Blocks:
    def process(audio_path, language, progress=gr.Progress()):
        if not audio_path:
            raise gr.Error("Upload or record a meeting first.")
        try:
            result = run(audio_path, transcriber, llm, language=language, progress=lambda f, m: progress(f, desc=m))
        except (AudioError, LLMError) as exc:
            raise gr.Error(str(exc))
        return segments_table(result.segments), minutes_markdown(result.minutes), result.segments

    with gr.Blocks(title="Sabha: meeting minutes") as demo:
        gr.Markdown("# Sabha\nUpload a Hinglish meeting recording to get a transcript and minutes.")
        with gr.Row():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Meeting recording")
            language = gr.Dropdown(
                LANGUAGES, value="en", label="Minutes language (change it any time to rewrite the minutes)"
            )
        go = gr.Button("Create minutes", variant="primary")
        minutes = gr.Markdown()
        transcript = gr.Dataframe(headers=["Time", "Speaker", "Text"], label="Transcript", wrap=True)
        gr.Markdown(
            "_Everyone is shown as SPEAKER_00 for now; telling speakers apart comes in a later version. "
            "The transcript text is sent to Groq to write the minutes. Audio is not stored._"
        )
        saved_segments = gr.State(None)
        go.click(process, inputs=[audio, language], outputs=[transcript, minutes, saved_segments])
        language.change(
            lambda segs, lang: regenerate_minutes(segs, lang, llm), inputs=[saved_segments, language], outputs=minutes
        )
    return demo


if __name__ == "__main__":
    from sabha.asr import from_env
    from sabha.gpu import GPUTranscriber, zero_gpu
    from sabha.llm import GroqClient

    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    transcriber, gpu = from_env(), zero_gpu()
    if gpu:  # on a ZeroGPU Space: load the model onto the GPU once, at start-up, as ZeroGPU requires
        transcriber.device = "cuda"
        transcriber.load()
    build_app(GPUTranscriber(transcriber, gpu), GroqClient()).launch()
