"""Speech to text. Whisper is behind a small interface so tests can use a fake."""

import os
from collections.abc import Mapping
from typing import Protocol

from .audio import Audio
from .schema import Segment


# Whisper-large-v3-turbo fine-tuned on Hindi-English speech (MUCS 2021): T-WER 18.8% on the
# MUCS blind test, against 24.3% for ready-made Whisper-large-v3. Trained and scored in Hindi mode.
DEFAULT_MODEL = "Vipranshkaushik/whisper-large-v3-turbo-hinglish"
DEFAULT_LANGUAGE = "hi"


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


def decode_clips(model, feature_extractor, tokenizer, clips, language: str | None = "hi",
                 timestamps: bool = True, safeguards: bool = True) -> list[str]:
    """One batch of clips (at most 30 s each, 16 kHz) to text. Used both by the app and to score the
    blind test, so the app decodes exactly as the reported numbers were measured."""
    import torch

    inputs = feature_extractor(clips, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    torch.manual_seed(13)
    with torch.inference_mode():
        tokens = model.generate(
            inputs.input_features.to(model.device, model.dtype),
            attention_mask=inputs.attention_mask.to(model.device),
            language=language,
            task="transcribe",
            return_timestamps=timestamps,
            **(SAFEGUARDS if safeguards else {"do_sample": False}),
        )
    # A clip with no speech makes transformers return the whole batch as floats.
    return tokenizer.batch_decode(tokens.long(), skip_special_tokens=True)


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
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None, language: str | None = None):
        self.model_id = model_id
        self.device = device
        self.language = language
        self._pipe = None

    def load(self):
        import torch
        from transformers import pipeline

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_id,
            device=device,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        )

    def transcribe_clips(self, clips: list, batch_size: int = 16) -> list[str]:
        """Short clips (at most 30 s each) at 16 kHz, in batches, decoded as the blind test was scored."""
        if self._pipe is None:
            self.load()
        p = self._pipe
        texts = []
        for i in range(0, len(clips), batch_size):
            texts += decode_clips(p.model, p.feature_extractor, p.tokenizer, clips[i : i + batch_size], self.language)
        return [t.strip() for t in texts]

    def transcribe(self, audio: Audio) -> list[Segment]:
        if self._pipe is None:
            self.load()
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


def from_env(env: Mapping[str, str] = os.environ) -> WhisperTranscriber:
    """The app's transcriber. SABHA_ASR_MODEL picks another model (e.g. openai/whisper-small for
    quick runs on a laptop CPU); SABHA_ASR_LANGUAGE picks the decoding language, "auto" to detect it."""
    language = env.get("SABHA_ASR_LANGUAGE", DEFAULT_LANGUAGE)
    return WhisperTranscriber(env.get("SABHA_ASR_MODEL", DEFAULT_MODEL), language=None if language == "auto" else language)
