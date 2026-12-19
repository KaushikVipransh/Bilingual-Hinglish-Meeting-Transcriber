import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from training.finetune import SpeechDataset, collate  # noqa: E402

START, EOS = 50258, 50257


class FakeProcessor:
    """Features hold the first sample of the clip; labels are start token, one id per word, end token."""

    def feature_extractor(self, audio, sampling_rate, return_tensors):
        assert sampling_rate == 16000
        return type("F", (), {"input_features": torch.full((1, 80, 4), float(audio[0]))})

    def tokenizer(self, text):
        return type("T", (), {"input_ids": [START] + [len(w) for w in text.split()] + [EOS]})


@pytest.fixture
def data(tmp_path):
    sf.write(tmp_path / "rec.wav", np.repeat(np.arange(10) / 10, 16000).astype(np.float32), 16000, subtype="FLOAT")
    rows = [
        {"id": "a", "audio_path": "rec.wav", "start": 3.0, "end": 5.0, "text": "file खोलें"},
        {"id": "b", "audio_path": "rec.wav", "start": 7.0, "end": 8.0, "text": "अब save पर click करें"},
    ]
    return SpeechDataset(rows, tmp_path, FakeProcessor())


def test_item_pairs_the_right_audio_with_its_text(data):
    item = data[1]
    assert len(data) == 2
    assert float(item["input_features"][0, 0]) == pytest.approx(0.7)
    assert item["labels"][-1] == EOS and len(item["labels"]) == 7


def test_collate_ignores_padding_but_keeps_the_end_token(data):
    batch = collate([data[0], data[1]], decoder_start_token_id=START)
    assert batch["input_features"].shape == (2, 80, 4)
    # the model adds the start token itself, so it must not be in the labels twice
    assert batch["labels"].shape == (2, 6)
    assert (batch["labels"] != START).all()
    assert batch["labels"][0].tolist()[2:] == [EOS, -100, -100, -100]
    assert batch["labels"][1].tolist()[-1] == EOS
