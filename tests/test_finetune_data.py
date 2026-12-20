import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from training.finetune import SpeechDataset, add_lora, collate, take_hours, train  # noqa: E402

START, EOS, NO_TIMES = 50258, 50257, 50363
ZERO = NO_TIMES + 1  # Whisper's <|0.00|>; each later id is 0.02 s more


class FakeTokenizer:
    def __call__(self, text):
        return type("T", (), {"input_ids": [START, NO_TIMES] + [len(w) for w in text.split()] + [EOS]})

    def convert_tokens_to_ids(self, token):
        assert token == "<|notimestamps|>"
        return NO_TIMES


class FakeProcessor:
    """Features hold the first sample of the clip; labels have one id per word."""

    tokenizer = FakeTokenizer()

    def feature_extractor(self, audio, sampling_rate, return_tensors):
        assert sampling_rate == 16000
        return type("F", (), {"input_features": torch.full((1, 80, 4), float(audio[0]))})


@pytest.fixture
def data(tmp_path):
    sf.write(tmp_path / "rec.wav", np.repeat(np.arange(10) / 10, 16000).astype(np.float32), 16000, subtype="FLOAT")
    rows = [
        {"id": "a", "audio_path": "rec.wav", "start": 3.0, "end": 5.0, "text": "file खोलें"},
        {"id": "b", "audio_path": "rec.wav", "start": 7.0, "end": 8.0, "text": "अब save पर click करें"},
    ]
    return SpeechDataset(rows, tmp_path, FakeProcessor())


def test_item_pairs_the_right_audio_with_its_text(data):
    assert len(data) == 2
    assert float(data[1]["input_features"][0, 0]) == pytest.approx(0.7)


def test_labels_carry_start_and_end_times_so_the_model_keeps_its_timestamps(data):
    # 2-second clip: <|0.00|> text <|2.00|> end
    assert data[0]["labels"] == [START, ZERO, 4, 5, ZERO + 100, EOS]


def test_collate_ignores_padding_but_keeps_the_end_token(data):
    batch = collate([data[0], data[1]], decoder_start_token_id=START)
    assert batch["input_features"].shape == (2, 80, 4)
    # the model adds the start token itself, so it must not be in the labels twice
    assert (batch["labels"] != START).all()
    assert batch["labels"][0].tolist() == [ZERO, 4, 5, ZERO + 100, EOS, -100, -100, -100]
    assert batch["labels"][1].tolist()[-1] == EOS


class RandomSpeech(torch.utils.data.Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        return {"input_features": torch.randn(8, 20, generator=g), "labels": [1, 5 + i, 6, 2]}


def tiny_model():
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    torch.manual_seed(0)
    size = dict(encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2)
    return add_lora(
        WhisperForConditionalGeneration(
            WhisperConfig(
                vocab_size=30, num_mel_bins=8, d_model=16, encoder_ffn_dim=16, decoder_ffn_dim=16,
                max_source_positions=10, max_target_positions=10, decoder_start_token_id=1,
                pad_token_id=0, bos_token_id=1, eos_token_id=2, suppress_tokens=None, begin_suppress_tokens=None, **size,
            )
        )
    )


def test_training_continues_from_the_last_checkpoint_after_an_interruption(tmp_path):
    pytest.importorskip("peft")
    options = dict(per_device_train_batch_size=4, save_steps=2, eval_steps=2, warmup_steps=1, dataloader_num_workers=0)
    train(tiny_model(), RandomSpeech(), RandomSpeech(), tmp_path, 1, max_steps=2, **options)
    assert (tmp_path / "checkpoint-2").exists()
    trainer = train(tiny_model(), RandomSpeech(), RandomSpeech(), tmp_path, 1, max_steps=4, **options)
    assert trainer.state.global_step == 4
    assert [h["step"] for h in trainer.state.log_history if "eval_loss" in h] == [2, 4]


def test_only_the_small_added_layers_are_trained():
    pytest.importorskip("peft")
    names = [n for n, p in tiny_model().named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)


def test_take_hours_picks_a_repeatable_random_part():
    rows = [{"id": str(i), "duration": 36.0} for i in range(500)]  # 5 hours
    part = take_hours(rows, 1)
    assert sum(r["duration"] for r in part) == pytest.approx(3600, abs=36)
    assert part == take_hours(rows[::-1], 1)
    assert [r["id"] for r in part] != [str(i) for i in range(len(part))]
    assert take_hours(rows, None) == rows


def test_saving_memory_still_trains_every_added_layer(tmp_path):
    # with the wrong checkpointing mode, the encoder's added layers silently get no gradient
    pytest.importorskip("peft")
    model = tiny_model()
    start = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n}
    options = dict(per_device_train_batch_size=4, warmup_steps=0, dataloader_num_workers=0, max_steps=2)
    trainer = train(model, RandomSpeech(), RandomSpeech(), tmp_path, 1, gradient_checkpointing=True, **options)
    assert trainer.args.gradient_checkpointing_kwargs == {"use_reentrant": False}
    end = {n: p.detach().cpu() for n, p in trainer.model.named_parameters() if "lora_B" in n}
    assert any("encoder" in n for n in end)
    assert [n for n in start if torch.equal(start[n], end[n])] == []


def test_run_stops_itself_at_the_time_limit_and_can_be_finished_later(tmp_path):
    pytest.importorskip("peft")
    options = dict(per_device_train_batch_size=4, warmup_steps=0, dataloader_num_workers=0, max_steps=6)
    stopped = train(tiny_model(), RandomSpeech(), RandomSpeech(), tmp_path, 1, max_hours=0, **options)
    assert stopped.state.global_step == 1 < stopped.state.max_steps
    assert (tmp_path / "checkpoint-1").exists()
    finished = train(tiny_model(), RandomSpeech(), RandomSpeech(), tmp_path, 1, max_hours=1, **options)
    assert finished.state.global_step == finished.state.max_steps == 6
