"""Read and clean the MUCS 2021 Hindi-English corpus (OpenSLR 104, Kaldi layout)."""

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

MIN_SECONDS = 0.5
MAX_SECONDS = 30.0  # Whisper's input window
MIN_CHARS_PER_SECOND = 2.0  # slower than this: the text does not cover the audio
MAX_CHARS_PER_SECOND = 30.0  # faster than anyone speaks: the timing is wrong

DEVANAGARI = re.compile("[\\u0900-\\u097f]")
LATIN = re.compile("[A-Za-z]")


@dataclass(frozen=True)
class Utterance:
    id: str
    recording: str
    speaker: str
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


def _read_pairs(path: Path) -> dict[str, str]:
    pairs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, _, value = line.strip().partition(" ")
            pairs[key] = value.strip()
    return pairs


def read_kaldi(split_dir: str | Path) -> list[Utterance]:
    """Read one split folder, keeping the file order.

    `train/` and `test/` keep their text in `transcripts/`; the blind test's `hindi/` uses `files/`.
    """
    folder = Path(split_dir) / "transcripts"
    if not folder.exists():
        folder = Path(split_dir) / "files"
    text = _read_pairs(folder / "text")
    speaker = _read_pairs(folder / "utt2spk")
    utterances = []
    for utt_id, rest in _read_pairs(folder / "segments").items():
        if utt_id not in text:
            raise ValueError(f"segment {utt_id} has no transcript")
        recording, start, end = rest.split()
        utterances.append(
            Utterance(utt_id, recording, speaker.get(utt_id, recording), float(start), float(end), text[utt_id])
        )
    return utterances


def problem(u: Utterance) -> str | None:
    """Why this utterance is unsafe to train on, or None. Never use this to filter the test split."""
    if not u.text.strip():
        return "empty_text"
    if u.duration < MIN_SECONDS:
        return "too_short"
    if u.duration > MAX_SECONDS:
        return "too_long"
    rate = len(u.text) / u.duration
    if rate < MIN_CHARS_PER_SECOND:
        return "text_too_short_for_audio"
    if rate > MAX_CHARS_PER_SECOND:
        return "text_too_long_for_audio"
    return None


def correct_times(
    utterances: list[Utterance], times: dict[str, dict], min_score: float
) -> tuple[list[Utterance], dict[str, int]]:
    """Use the times found by `training.align` and drop what is still unsafe to train on.

    `min_score` is the lowest alignment score to keep: below it the audio does not say the text.
    Returns the kept utterances and how many were removed for each reason.
    """
    kept, removed = [], Counter()
    for u in utterances:
        found = times.get(u.id)
        if found is None:
            removed["not_aligned"] += 1
        elif found["score"] < min_score:
            removed["text_does_not_match_audio"] += 1
        else:
            moved = replace(u, start=found["start"], end=found["end"])
            if reason := problem(moved):
                removed[reason] += 1
            else:
                kept.append(moved)
    return kept, dict(removed)


def split_validation(
    utterances: list[Utterance], fraction: float = 0.05, seed: int = 13
) -> tuple[list[Utterance], list[Utterance]]:
    """Hold out whole recordings until they cover `fraction` of the audio."""
    seconds: dict[str, float] = {}
    for u in utterances:
        seconds[u.recording] = seconds.get(u.recording, 0.0) + u.duration
    recordings = sorted(seconds)
    random.Random(seed).shuffle(recordings)

    target, held, chosen = fraction * sum(seconds.values()), 0.0, set()
    for rec in recordings:
        if held >= target:
            break
        chosen.add(rec)
        held += seconds[rec]
    return (
        [u for u in utterances if u.recording not in chosen],
        [u for u in utterances if u.recording in chosen],
    )


def write_manifest(utterances: list[Utterance], split: str, audio_dir: str, path: str | Path) -> None:
    """Write JSON lines. Audio stays as full recordings; `start`/`end` say which part to load."""
    with open(path, "w", encoding="utf-8") as f:
        for u in utterances:
            row = {
                "id": u.id,
                "audio_path": f"{audio_dir}/{u.recording}.wav",
                "start": u.start,
                "end": u.end,
                "duration": u.duration,
                "text": u.text,
                "speaker": u.speaker,
                "split": split,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(utterances: list[Utterance]) -> dict:
    words = [w for u in utterances for w in u.text.split()]
    devanagari = sum(bool(DEVANAGARI.search(w)) for w in words)
    latin = sum(bool(LATIN.search(w)) and not DEVANAGARI.search(w) for w in words)
    return {
        "utterances": len(utterances),
        "recordings": len({u.recording for u in utterances}),
        "speakers": len({u.speaker for u in utterances}),
        "hours": round(sum(u.duration for u in utterances) / 3600, 2),
        "words": len(words),
        "devanagari_word_pct": round(100 * devanagari / max(len(words), 1), 1),
        "latin_word_pct": round(100 * latin / max(len(words), 1), 1),
    }
