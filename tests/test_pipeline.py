import numpy as np
import pytest
import soundfile as sf

from sabha.audio import AudioError
from sabha.pipeline import MeetingResult, run
from sabha.schema import Segment

MINUTES = '{"summary": "Short sync.", "decisions": [], "action_items": [], "open_questions": []}'


class FakeTranscriber:
    def transcribe(self, audio):
        return [Segment(id=0, start=0.0, end=1.0, text="Hello sab log")]


class FakeLLM:
    def complete(self, system, user, json_mode=True):
        return MINUTES


def write_tone(path, seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    sf.write(path, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 16000)


def test_run_returns_segments_and_minutes(tmp_path):
    path = tmp_path / "m.wav"
    write_tone(path)
    result = run(path, FakeTranscriber(), FakeLLM(), language="hinglish")
    assert isinstance(result, MeetingResult)
    assert result.segments[0].text == "Hello sab log"
    assert result.minutes.language == "hinglish"


def test_progress_increases_and_ends_at_one(tmp_path):
    path = tmp_path / "m.wav"
    write_tone(path)
    seen = []
    run(path, FakeTranscriber(), FakeLLM(), progress=lambda frac, msg: seen.append(frac))
    assert seen == sorted(seen)
    assert seen[-1] == 1.0


def test_silent_file_error_reaches_the_caller(tmp_path):
    path = tmp_path / "quiet.wav"
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(AudioError, match="No speech found"):
        run(path, FakeTranscriber(), FakeLLM())


def test_no_words_recognised_stops_before_the_llm(tmp_path):
    class NothingHeard:
        def transcribe(self, audio):
            return []

    class MustNotBeCalled:
        def complete(self, *a, **k):
            raise AssertionError("LLM called on an empty transcript")

    path = tmp_path / "noise.wav"
    write_tone(path)
    with pytest.raises(AudioError, match="No speech found"):
        run(path, NothingHeard(), MustNotBeCalled())
