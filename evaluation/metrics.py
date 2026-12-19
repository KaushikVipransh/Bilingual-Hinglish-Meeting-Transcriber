"""Word, character and transliterated word error rates.

All rates are pooled: total errors over total reference length, not a mean of sentence rates.
Text invented where the reference is empty counts as errors. The official MUCS script skips
those sentences and keeps punctuation, so use that script, not this one, to compare with
published MUCS numbers.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from sabha.script import normalize_text

Mapping = dict[str, str]  # Devanagari spelling -> English word, both normalized


@dataclass(frozen=True)
class ErrorRate:
    errors: int
    reference_length: int

    @property
    def rate(self) -> float:
        return self.errors / self.reference_length


def _distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Edit distance, one numpy row per reference token."""
    n = len(hyp)
    steps = np.arange(n + 1)
    row = steps.copy()
    hyp_array = np.array(hyp, dtype=object)
    mismatch: dict[str, np.ndarray] = {}
    for i, r in enumerate(ref, 1):
        if r not in mismatch:
            mismatch[r] = np.fromiter((h != r for h in hyp_array), dtype=np.int64, count=n)
        new = np.empty_like(row)
        new[0] = i
        new[1:] = np.minimum(row[:-1] + mismatch[r], row[1:] + 1)  # substitute/match, delete
        row = np.minimum.accumulate(new - steps) + steps  # insert
    return int(row[-1])


def _score(references: Sequence[str], hypotheses: Sequence[str], split: Callable[[str], list[str]]) -> ErrorRate:
    if len(references) != len(hypotheses):
        raise ValueError(f"{len(references)} references but {len(hypotheses)} hypotheses")
    errors = length = 0
    for ref_text, hyp_text in zip(references, hypotheses):
        ref, hyp = split(normalize_text(ref_text)), split(normalize_text(hyp_text))
        errors += _distance(ref, hyp)
        length += len(ref)
    if length == 0:
        raise ValueError("no reference text to score against")
    return ErrorRate(errors, length)


def wer(references: Sequence[str], hypotheses: Sequence[str]) -> ErrorRate:
    return _score(references, hypotheses, str.split)


def cer(references: Sequence[str], hypotheses: Sequence[str]) -> ErrorRate:
    return _score(references, hypotheses, list)


def load_mapping(path: str | Path) -> Mapping:
    """Read `hin2engwords.txt` from the MUCS blind test download: one "Devanagari English" pair per line."""
    mapping: Mapping = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"{path}, line {number}: expected a Devanagari and an English word")
        mapping.setdefault(normalize_text(fields[0]), normalize_text(fields[1]))
    return mapping


def t_wer(references: Sequence[str], hypotheses: Sequence[str], mapping: Mapping) -> ErrorRate:
    """Transliterated WER (Diwan et al., MUCS 2021): an English word is correct in either script.

    The original converts only the hypothesis, because the blind test references write English
    in Latin script. We convert the reference too: the standard test references use both scripts.
    """

    def words(text: str) -> list[str]:
        return [mapping.get(word, word) for word in text.split()]

    return _score(references, hypotheses, words)
