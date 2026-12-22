from sabha.diarize import Turn, Word, assign_speakers
from sabha.schema import Segment


def seg(i, start, end, text):
    return Segment(id=i, start=start, end=end, text=text)


def test_each_segment_gets_the_speaker_who_talks_most_during_it():
    turns = [Turn(0.0, 4.0, "B"), Turn(4.0, 10.0, "A")]
    out = assign_speakers([seg(0, 0.0, 3.0, "one"), seg(1, 3.0, 9.0, "two")], turns)
    assert [s.speaker for s in out] == ["SPEAKER_00", "SPEAKER_01"]  # B spoke first, so B is SPEAKER_00


def test_a_segment_in_silence_between_turns_goes_to_the_nearest_speaker():
    turns = [Turn(0.0, 2.0, "A"), Turn(8.0, 10.0, "B")]
    out = assign_speakers([seg(0, 0.5, 1.5, "early"), seg(1, 6.5, 7.5, "late")], turns)
    assert [s.speaker for s in out] == ["SPEAKER_00", "SPEAKER_01"]  # "late" is 0.5 s from B, 4.5 s from A


def test_without_turns_everyone_stays_one_speaker():
    out = assign_speakers([seg(0, 0.0, 1.0, "x")], [])
    assert out[0].speaker == "SPEAKER_00"


def test_with_word_times_a_segment_is_split_where_the_speaker_changes():
    turns = [Turn(0.0, 2.0, "A"), Turn(2.0, 5.0, "B"), Turn(5.0, 6.0, "A")]
    words = [
        [Word(0.0, 0.5, "kal"), Word(0.5, 1.5, "meeting"), Word(2.1, 2.6, "theek"), Word(2.6, 3.0, "hai,"),
         Word(3.0, 4.5, "main"), Word(5.1, 5.8, "done")],
    ]
    out = assign_speakers([seg(0, 0.0, 6.0, "kal meeting theek hai, main done")], turns, words)
    assert [(s.speaker, s.text) for s in out] == [
        ("SPEAKER_00", "kal meeting"),
        ("SPEAKER_01", "theek hai, main"),
        ("SPEAKER_00", "done"),
    ]
    assert [s.id for s in out] == [0, 1, 2]
    assert (out[1].start, out[1].end) == (2.1, 4.5)


def test_segments_keep_their_order_and_get_new_consecutive_ids():
    turns = [Turn(0.0, 1.0, "A"), Turn(1.0, 2.0, "B")]
    words = [[Word(0.0, 0.5, "a"), Word(1.2, 1.5, "b")], [Word(1.6, 1.9, "c")]]
    out = assign_speakers([seg(0, 0.0, 1.5, "a b"), seg(1, 1.6, 1.9, "c")], turns, words)
    assert [(s.id, s.speaker, s.text) for s in out] == [(0, "SPEAKER_00", "a"), (1, "SPEAKER_01", "b"), (2, "SPEAKER_01", "c")]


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
