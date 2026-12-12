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
