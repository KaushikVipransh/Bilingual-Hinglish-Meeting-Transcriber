from pathlib import Path

import pytest

from sabha.asr import WhisperTranscriber, chunks_to_segments

FIXTURES = Path(__file__).parent / "fixtures"


def test_chunks_become_numbered_segments_with_stripped_text():
    chunks = [
        {"text": " Namaste sabko,", "timestamp": (0.0, 2.5)},
        {"text": " aaj budget discuss karenge. ", "timestamp": (2.5, 6.0)},
    ]
    segs = chunks_to_segments(chunks)
    assert [s.id for s in segs] == [0, 1]
    assert segs[0].text == "Namaste sabko,"
    assert (segs[1].start, segs[1].end) == (2.5, 6.0)
    assert all(s.speaker == "SPEAKER_00" for s in segs)


def test_empty_text_chunks_are_dropped_and_ids_stay_consecutive():
    chunks = [
        {"text": "First.", "timestamp": (0.0, 1.0)},
        {"text": "   ", "timestamp": (1.0, 2.0)},
        {"text": "Third.", "timestamp": (2.0, 3.0)},
    ]
    segs = chunks_to_segments(chunks)
    assert [s.text for s in segs] == ["First.", "Third."]
    assert [s.id for s in segs] == [0, 1]


def test_missing_end_time_uses_next_start_or_one_second():
    chunks = [
        {"text": "A", "timestamp": (0.0, None)},
        {"text": "B", "timestamp": (3.0, None)},
    ]
    segs = chunks_to_segments(chunks)
    assert segs[0].end == 3.0
    assert segs[1].end == 4.0


@pytest.mark.slow
def test_real_whisper_small_transcribes_english_clip():
    from sabha.audio import load_audio

    segs = WhisperTranscriber(language="en").transcribe(load_audio(FIXTURES / "hello.wav"))
    assert "meeting" in " ".join(s.text for s in segs).lower()


class RecordingPipe:
    """Stands in for the Hugging Face pipeline and records how it was called."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.kwargs = None

    def __call__(self, inputs, **kwargs):
        self.kwargs = kwargs
        return {"chunks": self.chunks}


def test_transcriber_uses_long_form_mode_with_hallucination_safeguards():
    import numpy as np

    from sabha.audio import Audio

    t = WhisperTranscriber()
    t._pipe = RecordingPipe([{"text": "Hi", "timestamp": (0.0, 1.0)}])
    t.transcribe(Audio(samples=np.zeros(16000, dtype=np.float32)))
    assert "chunk_length_s" not in t._pipe.kwargs
    gen = t._pipe.kwargs["generate_kwargs"]
    assert gen["condition_on_prev_tokens"] is False
    assert gen["compression_ratio_threshold"] == 1.35
    assert gen["no_speech_threshold"] == 0.6
    assert gen["temperature"][0] == 0.0 and len(gen["temperature"]) > 1


def test_consecutive_repeated_segments_are_collapsed():
    chunks = [{"text": "Thank you very much.", "timestamp": (float(i), float(i + 1))} for i in range(6)]
    chunks.insert(0, {"text": "Let's start.", "timestamp": (0.0, 0.5)})
    segs = chunks_to_segments(chunks)
    assert [s.text for s in segs] == ["Let's start.", "Thank you very much."]
