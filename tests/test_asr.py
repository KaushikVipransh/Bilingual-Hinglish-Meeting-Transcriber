from pathlib import Path

import pytest

from sabha.asr import DEFAULT_MODEL, WhisperTranscriber, chunks_to_segments, from_env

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

    segs = WhisperTranscriber("openai/whisper-small", language="en").transcribe(load_audio(FIXTURES / "hello.wav"))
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


def test_app_uses_the_fine_tuned_hinglish_model_in_hindi_mode_by_default():
    t = from_env({})
    assert DEFAULT_MODEL == "Vipranshkaushik/whisper-large-v3-turbo-hinglish"
    assert t.model_id == DEFAULT_MODEL
    assert t.language == "hi"  # how it was trained and scored on the blind test


def test_model_and_language_can_be_changed_with_environment_variables():
    t = from_env({"SABHA_ASR_MODEL": "openai/whisper-small", "SABHA_ASR_LANGUAGE": "auto"})
    assert t.model_id == "openai/whisper-small"
    assert t.language is None  # Whisper detects the language itself


def test_hindi_mode_reaches_the_model():
    import numpy as np

    from sabha.audio import Audio

    t = from_env({})
    t._pipe = RecordingPipe([{"text": "Hi", "timestamp": (0.0, 1.0)}])
    t.transcribe(Audio(samples=np.zeros(16000, dtype=np.float32)))
    assert t._pipe.kwargs["generate_kwargs"]["language"] == "hi"


@pytest.mark.slow
def test_real_fine_tuned_model_keeps_english_words_in_roman_script():
    from sabha.audio import load_audio

    text = " ".join(s.text for s in from_env({}).transcribe(load_audio(FIXTURES / "hello.wav")))
    assert "meeting" in text.lower()


class FakeInputs:
    def __init__(self, n):
        import torch

        self.input_features = torch.zeros(n, 128, 3000)
        self.attention_mask = torch.ones(n, 3000, dtype=torch.long)


class FakeWhisper:
    """Stands in for the model, feature extractor and tokenizer that the pipeline holds."""

    def __init__(self):
        import torch

        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.generate_calls, self.decoded_dtypes = [], []
        self.model, self.feature_extractor, self.tokenizer = self, self, self

    def __call__(self, clips, **kwargs):  # feature extractor
        assert kwargs["sampling_rate"] == 16000 and kwargs["return_attention_mask"]
        return FakeInputs(len(clips))

    def generate(self, features, **kwargs):
        import torch

        self.generate_calls.append((len(features), kwargs))
        return torch.zeros(len(features), 4)  # floats, as transformers returns when a clip has no speech

    def batch_decode(self, tokens, skip_special_tokens):
        self.decoded_dtypes.append(tokens.dtype)
        return [" text "] * len(tokens)


def test_clips_are_decoded_in_batches_exactly_as_the_blind_test_was_scored():
    pytest.importorskip("torch")  # the fast tests on GitHub run without it
    import numpy as np
    import torch

    t = from_env({})
    t._pipe = FakeWhisper()
    texts = t.transcribe_clips([np.zeros(16000, dtype=np.float32)] * 20)
    assert texts == ["text"] * 20
    assert [n for n, _ in t._pipe.generate_calls] == [16, 4]
    kwargs = t._pipe.generate_calls[0][1]
    assert kwargs["language"] == "hi" and kwargs["task"] == "transcribe" and kwargs["return_timestamps"] is True
    assert kwargs["temperature"][0] == 0.0 and kwargs["compression_ratio_threshold"] == 1.35
    assert t._pipe.decoded_dtypes == [torch.long, torch.long]
