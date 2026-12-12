"""Speech to text. Whisper is behind a small interface so tests can use a fake."""

from typing import Protocol

from .audio import Audio
from .schema import Segment


class Transcriber(Protocol):
    def transcribe(self, audio: Audio) -> list[Segment]: ...


def chunks_to_segments(chunks: list[dict]) -> list[Segment]:
    """Turn Hugging Face pipeline chunks into numbered segments, dropping empty ones."""
    kept = [c for c in chunks if c["text"].strip()]
    segments = []
    for i, chunk in enumerate(kept):
        start, end = chunk["timestamp"]
        if end is None:
            end = kept[i + 1]["timestamp"][0] if i + 1 < len(kept) else start + 1.0
        segments.append(Segment(id=i, start=start, end=max(end, start), text=chunk["text"].strip()))
    return segments


class WhisperTranscriber:
    def __init__(self, model_id: str = "openai/whisper-small", device: str | None = None, language: str | None = None):
        self.model_id = model_id
        self.device = device
        self.language = language
        self._pipe = None

    def _load(self):
        import torch
        from transformers import pipeline

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_id,
            device=device,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        )

    def transcribe(self, audio: Audio) -> list[Segment]:
        if self._pipe is None:
            self._load()
        generate_kwargs = {"task": "transcribe"}
        if self.language:
            generate_kwargs["language"] = self.language
        result = self._pipe(
            {"raw": audio.samples, "sampling_rate": audio.sample_rate},
            chunk_length_s=30,
            return_timestamps=True,
            generate_kwargs=generate_kwargs,
        )
        return chunks_to_segments(result.get("chunks", []))
