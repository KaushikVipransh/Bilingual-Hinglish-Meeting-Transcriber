"""Who spoke when: speaker turns from a diarization model, matched to the transcript."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .audio import Audio
from .schema import Segment


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


class Diarizer(Protocol):
    def diarize(self, audio: Audio) -> list[Turn]: ...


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


def _speaker(turns: list[Turn], start: float, end: float) -> str:
    """The speaker who talks most between start and end; in silence, the nearest one."""
    overlap: dict[str, float] = {}
    for t in turns:
        shared = min(end, t.end) - max(start, t.start)
        if shared > 0:
            overlap[t.speaker] = overlap.get(t.speaker, 0.0) + shared
    if overlap:
        return max(overlap, key=overlap.get)
    middle = (start + end) / 2
    return min(turns, key=lambda t: max(t.start - middle, middle - t.end, 0.0)).speaker


def assign_speakers(
    segments: list[Segment], turns: list[Turn], words: list[list[Word]] | None = None
) -> list[Segment]:
    """Label each segment with its speaker, numbered SPEAKER_00, SPEAKER_01, ... in order of first
    appearance. With word times (one list per segment), a segment is split where the speaker changes."""
    if not turns:
        return segments
    pieces: list[list] = []  # [speaker, start, end, text, index of the segment it came from]
    for i, s in enumerate(segments):
        seg_words = words[i] if words and words[i] else None
        if not seg_words:
            pieces.append([_speaker(turns, s.start, s.end), s.start, s.end, s.text, i])
            continue
        for w in seg_words:
            who = _speaker(turns, w.start, w.end)
            if pieces and pieces[-1][0] == who and pieces[-1][4] == i:
                pieces[-1][2], pieces[-1][3] = w.end, f"{pieces[-1][3]} {w.text}"
            else:
                pieces.append([who, w.start, w.end, w.text, i])
    names: dict[str, str] = {}
    out = []
    for n, (who, start, end, text, _) in enumerate(pieces):
        names.setdefault(who, f"SPEAKER_{len(names):02d}")
        out.append(Segment(id=n, start=start, end=max(end, start), speaker=names[who], text=text.strip()))
    return out
