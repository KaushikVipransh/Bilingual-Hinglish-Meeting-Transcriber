"""Speech to text. Whisper is behind a small interface so tests can use a fake."""

from typing import Protocol

from .audio import Audio
from .schema import Segment


class Transcriber(Protocol):
    def transcribe(self, audio: Audio) -> list[Segment]: ...


# Whisper's standard long-recording safeguards against invented or looping text
# (e.g. "Thank you very much" repeated over music).
SAFEGUARDS = {
    "condition_on_prev_tokens": False,
    "compression_ratio_threshold": 1.35,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def chunks_to_segments(chunks: list[dict]) -> list[Segment]:
    """Turn Hugging Face pipeline chunks into numbered segments.

    Drops empty chunks and any chunk that repeats the text of the one before it.
    """
    kept = []
    for c in chunks:
        if c["text"].strip() and not (kept and _norm(kept[-1]["text"]) == _norm(c["text"])):
            kept.append(c)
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
        generate_kwargs = {"task": "transcribe", **SAFEGUARDS}
        if self.language:
            generate_kwargs["language"] = self.language
        # No chunk_length_s: Whisper's own sequential long-form mode, which supports the safeguards.
        result = self._pipe(
            {"raw": audio.samples, "sampling_rate": audio.sample_rate},
            return_timestamps=True,
            generate_kwargs=generate_kwargs,
        )
        return chunks_to_segments(result.get("chunks", []))
