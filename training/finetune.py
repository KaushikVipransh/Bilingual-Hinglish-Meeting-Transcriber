"""Feed MUCS manifests to Whisper for fine-tuning."""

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
        return {"input_features": features, "labels": self.processor.tokenizer(row["text"]).input_ids}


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
