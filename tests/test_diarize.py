import pytest

from sabha.diarize import Turn


class FakeTurn:
    def __init__(self, start, end):
        self.start, self.end = start, end


class FakeOutput:
    def __init__(self, turns):
        self.exclusive_speaker_diarization = turns


class RecordingPipeline:
    def __init__(self):
        self.inputs = None

    def __call__(self, inputs):
        self.inputs = inputs
        return FakeOutput([(FakeTurn(0.0, 1.5), "SPEAKER_01"), (FakeTurn(1.5, 3.0), "SPEAKER_00")])


def test_pyannote_gets_audio_from_memory_and_its_non_overlapping_turns_are_returned():
    pytest.importorskip("torch")  # the fast tests on GitHub run without it
    import numpy as np

    from sabha.audio import Audio
    from sabha.diarize import PyannoteDiarizer

    d = PyannoteDiarizer()
    d._pipeline = RecordingPipeline()
    turns = d.diarize(Audio(samples=np.zeros(48000, dtype=np.float32)))
    assert turns == [Turn(0.0, 1.5, "SPEAKER_01"), Turn(1.5, 3.0, "SPEAKER_00")]
    waveform = d._pipeline.inputs["waveform"]
    assert tuple(waveform.shape) == (1, 48000) and d._pipeline.inputs["sample_rate"] == 16000


def test_diarizer_model_can_be_a_local_folder_or_a_hub_name():
    from sabha.diarize import DEFAULT_DIARIZATION_MODEL, diarizer_from_env

    assert DEFAULT_DIARIZATION_MODEL == "pyannote/speaker-diarization-community-1"
    assert diarizer_from_env({}).model == DEFAULT_DIARIZATION_MODEL
    assert diarizer_from_env({"SABHA_DIARIZATION_MODEL": "/kaggle/input/c1"}).model == "/kaggle/input/c1"
    assert diarizer_from_env({"SABHA_DIARIZATION_MODEL": "none"}) is None


def test_turns_become_clips_of_one_speaker_no_longer_than_30_seconds():
    from sabha.diarize import clips_from_turns

    turns = [Turn(0.0, 2.0, "A"), Turn(2.5, 4.0, "A"), Turn(4.0, 6.0, "B"), Turn(9.0, 10.0, "B"), Turn(10.0, 75.0, "A")]
    clips = clips_from_turns(turns, max_seconds=30.0, max_gap=1.0)
    assert [(c.start, c.end, c.speaker) for c in clips] == [
        (0.0, 4.0, "A"),  # short pause, same speaker: joined
        (4.0, 6.0, "B"),
        (9.0, 10.0, "B"),  # 3 s of silence: a new clip
        (10.0, 31.666666666666668, "A"), (31.666666666666668, 53.333333333333336, "A"), (53.333333333333336, 75.0, "A"),
    ]
    assert all(c.end - c.start <= 30.0 for c in clips)


class FixedDiarizer:
    def __init__(self, turns):
        self.turns = turns

    def diarize(self, audio):
        return self.turns


class ClipRecorder:
    def __init__(self):
        self.lengths = []

    def transcribe_clips(self, clips):
        self.lengths = [len(c) for c in clips]
        return [f"text {i}" for i in range(len(clips))] if len(clips) != 2 else ["pehla", " "]


def test_speaker_transcriber_transcribes_each_turn_and_labels_it():
    import numpy as np

    from sabha.audio import Audio
    from sabha.diarize import SpeakerTranscriber

    asr = ClipRecorder()
    t = SpeakerTranscriber(FixedDiarizer([Turn(0.0, 1.0, "X"), Turn(3.0, 4.5, "Y")]), asr)
    segments = t.transcribe(Audio(samples=np.zeros(16000 * 5, dtype=np.float32)))
    assert asr.lengths == [16000, 24000]
    assert [(s.id, s.speaker, s.text, s.start, s.end) for s in segments] == [(0, "SPEAKER_00", "pehla", 0.0, 1.0)]  # empty text dropped


def test_without_any_speech_turns_the_transcript_is_empty():
    import numpy as np

    from sabha.audio import Audio
    from sabha.diarize import SpeakerTranscriber

    t = SpeakerTranscriber(FixedDiarizer([]), ClipRecorder())
    assert t.transcribe(Audio(samples=np.zeros(16000, dtype=np.float32))) == []


def test_pyannote_counts_as_unavailable_when_it_cannot_be_imported(monkeypatch):
    import sys

    from sabha.diarize import pyannote_loads

    monkeypatch.setitem(sys.modules, "pyannote.audio", None)  # import now raises ImportError
    assert pyannote_loads() is False


def test_pyannote_check_loads_the_pipelines_where_the_blocked_library_is_used(monkeypatch):
    import importlib

    from sabha.diarize import pyannote_loads

    names = []
    monkeypatch.setattr(importlib, "import_module", lambda name: names.append(name))
    pyannote_loads()
    assert names == ["pyannote.audio.pipelines"]


def test_clips_shorter_than_half_a_second_are_dropped():
    from sabha.diarize import clips_from_turns

    turns = [Turn(0.0, 3.0, "A"), Turn(3.0, 3.3, "B"), Turn(5.0, 5.0, "B"), Turn(6.0, 8.0, "A")]
    assert [(c.start, c.end, c.speaker) for c in clips_from_turns(turns)] == [(0.0, 3.0, "A"), (6.0, 8.0, "A")]
