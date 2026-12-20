"""Fine-tune Whisper on MUCS manifests with LoRA."""

import random
import time
from functools import partial
from pathlib import Path
from typing import Sequence

import soundfile as sf
import torch

RATE = 16000


class SpeechDataset(torch.utils.data.Dataset):
    """One manifest row per item: log-mel features of the clip and the token ids of its text."""

    def __init__(self, rows: Sequence[dict], data_dir: str | Path, processor):
        self.rows, self.data_dir, self.processor = rows, Path(data_dir), processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        audio, rate = sf.read(
            self.data_dir / row["audio_path"],
            start=round(row["start"] * RATE),
            stop=round(row["end"] * RATE),
            dtype="float32",
        )
        if rate != RATE:
            raise ValueError(f"{row['audio_path']} is {rate} Hz, expected {RATE}")
        features = self.processor.feature_extractor(audio, sampling_rate=RATE, return_tensors="pt").input_features[0]
        return {"input_features": features, "labels": self._labels(row)}

    def _labels(self, row: dict) -> list[int]:
        """Text with the clip's start and end times, so the model keeps giving timestamps.

        The app needs them, and training only on text without times makes Whisper forget them.
        """
        tokenizer = self.processor.tokenizer
        ids = list(tokenizer(row["text"]).input_ids)
        no_times = tokenizer.convert_tokens_to_ids("<|notimestamps|>")
        zero = no_times + 1  # <|0.00|>; each later id is 0.02 s more
        ids[ids.index(no_times)] = zero
        ids.insert(len(ids) - 1, zero + round((row["end"] - row["start"]) / 0.02))
        return ids


def collate(items: Sequence[dict], decoder_start_token_id: int) -> dict:
    """Stack a batch. Padding becomes -100, which the loss ignores; real end tokens are kept."""
    labels = []
    for item in items:
        ids = item["labels"]
        if ids[0] == decoder_start_token_id:
            ids = ids[1:]  # the model puts the start token in front by itself
        labels.append(torch.tensor(ids))
    return {
        "input_features": torch.stack([item["input_features"] for item in items]),
        "labels": torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100),
    }


def take_hours(rows: Sequence[dict], hours: float | None, seed: int = 13) -> Sequence[dict]:
    """A random part of about `hours` of audio, the same every time; everything if `hours` is None."""
    if hours is None:
        return rows
    mixed = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(mixed)
    part, seconds = [], 0.0
    for row in mixed:
        if seconds + row["duration"] > hours * 3600:
            break
        part.append(row)
        seconds += row["duration"]
    return part


def add_lora(model, rank: int = 32):
    """Freeze Whisper and add small trainable layers (about 1.4% of Whisper-small's size)."""
    from peft import LoraConfig, get_peft_model

    return get_peft_model(
        model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])
    )


def train(
    model,
    train_data,
    validation_data,
    out_dir: str | Path,
    decoder_start_token_id: int,
    max_hours: float | None = None,
    **options,
):
    """Train, saving checkpoints, and continue from the last one in `out_dir` if there is one.

    After `max_hours` it saves a checkpoint and stops, so that Kaggle does not cut it off. The run
    is complete when `trainer.state.global_step == trainer.state.max_steps`.
    """
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    settings = {
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 8,
        "learning_rate": 1e-3,
        "warmup_steps": 500,
        "num_train_epochs": 3,
        "fp16": torch.cuda.is_available(),
        "eval_strategy": "steps",
        "eval_steps": 500,
        "save_steps": 500,
        "save_total_limit": 2,
        "logging_steps": 50,
        "dataloader_num_workers": 4,
        "seed": 13,
        # only used with gradient_checkpointing=True; the other mode skips the encoder's added layers
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
    } | options
    started = time.monotonic()

    class StopInTime(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if max_hours is not None and time.monotonic() - started >= max_hours * 3600:
                control.should_save = control.should_training_stop = True
            return control

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=str(out_dir), remove_unused_columns=False, label_names=["labels"], report_to="none", **settings
        ),
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=partial(collate, decoder_start_token_id=decoder_start_token_id),
        callbacks=[StopInTime()],
    )
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(out_dir)) if Path(out_dir).exists() else None)
    return trainer
