"""Who spoke when: find the speaker turns first, then transcribe each turn as its own short clip.

Clips of at most 30 s from one speaker are how the fine-tuned Whisper was trained and tested;
its word times and whole-recording timestamps proved unreliable (Phase 4 check, 23 Dec 2026).
"""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .audio import Audio
from .schema import Segment


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str


class Diarizer(Protocol):
    def diarize(self, audio: Audio) -> list[Turn]: ...


class ClipTranscriber(Protocol):
    def transcribe_clips(self, clips: list[np.ndarray]) -> list[str]: ...


# pyannote community-1 (CC BY 4.0). Gated on Hugging Face: accept its terms once, then use a token.
DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


class PyannoteDiarizer:
    def __init__(self, model: str = DEFAULT_DIARIZATION_MODEL, device: str | None = None):
        self.model = model
        self.device = device
        self._pipeline = None

    def load(self):
        import torch
        from pyannote.audio import Pipeline

        self._pipeline = Pipeline.from_pretrained(self.model, token=os.environ.get("HF_TOKEN"))
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipeline.to(torch.device(device))

    def diarize(self, audio: Audio) -> list[Turn]:
        import torch

        if self._pipeline is None:
            self.load()
        # Audio is passed from memory, so pyannote's own file reader (torchcodec) is never needed.
        output = self._pipeline({"waveform": torch.from_numpy(audio.samples)[None], "sample_rate": audio.sample_rate})
        # The "exclusive" version gives one speaker at a time, which is what a transcript needs.
        return [Turn(float(t.start), float(t.end), str(s)) for t, s in output.exclusive_speaker_diarization]


def diarizer_from_env(env: Mapping[str, str] = os.environ) -> PyannoteDiarizer | None:
    """SABHA_DIARIZATION_MODEL: a Hub name or a local folder; "none" turns speaker labels off."""
    model = env.get("SABHA_DIARIZATION_MODEL", DEFAULT_DIARIZATION_MODEL)
    return None if model == "none" else PyannoteDiarizer(model)


def clips_from_turns(
    turns: list[Turn], max_seconds: float = 30.0, max_gap: float = 1.0, min_seconds: float = 0.5
) -> list[Turn]:
    """Join a speaker's turns separated by short pauses; split anything longer than max_seconds
    into equal parts, so each clip fits Whisper's 30-second window. Clips shorter than min_seconds
    are dropped: alone, Whisper turned them into invented text (AMI check, 23 Dec 2026)."""
    spans: list[list] = []
    for t in sorted(turns, key=lambda t: t.start):
        if spans and spans[-1][2] == t.speaker and t.start - spans[-1][1] <= max_gap:
            spans[-1][1] = max(spans[-1][1], t.end)
        else:
            spans.append([t.start, t.end, t.speaker])
    clips = []
    for start, end, speaker in spans:
        parts = max(1, math.ceil((end - start) / max_seconds))
        step = (end - start) / parts
        clips.extend(
            Turn(start + i * step, end if i == parts - 1 else start + (i + 1) * step, speaker) for i in range(parts)
        )
    return [c for c in clips if c.end - c.start >= min_seconds]


class SpeakerTranscriber:
    """A Transcriber: speaker turns from `diarizer`, each turn's audio transcribed by `asr`."""

    def __init__(self, diarizer: Diarizer, asr: ClipTranscriber):
        self.diarizer, self.asr = diarizer, asr

    def transcribe(self, audio: Audio) -> list[Segment]:
        clips = clips_from_turns(self.diarizer.diarize(audio))
        if not clips:
            return []
        rate = audio.sample_rate
        texts = self.asr.transcribe_clips([audio.samples[int(c.start * rate) : int(c.end * rate)] for c in clips])
        names: dict[str, str] = {}
        segments = []
        for clip, text in zip(clips, texts):
            if text.strip():
                names.setdefault(clip.speaker, f"SPEAKER_{len(names):02d}")
                segments.append(
                    Segment(id=len(segments), start=clip.start, end=clip.end, speaker=names[clip.speaker], text=text.strip())
                )
        return segments


def pyannote_loads() -> bool:
    """False where pyannote is missing or cannot load (e.g. a Windows laptop whose Smart App Control
    blocks one of its libraries); the app then runs without speaker labels."""
    import importlib

    try:
        importlib.import_module("pyannote.audio.pipelines")  # loads scikit-learn too
    except (ImportError, OSError):
        return False
    return True
