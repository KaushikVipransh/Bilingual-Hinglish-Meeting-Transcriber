"""Find when each sentence of a recording was really spoken (CTC forced alignment).

The MUCS training times are rounded to whole seconds, so clips often cut words at the edges.
"""

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from sabha.script import normalize_text

FRAMES_PER_SECOND = 50

Span = tuple[int, int]


def align_tokens(
    logp: np.ndarray, tokens: Sequence[int], windows: Sequence[Span] | None = None, blank: int = 0
) -> tuple[list[Span], list[float]]:
    """Best placement of `tokens`, in order, on the frames of `logp` (frames x symbols).

    Returns each token's (first frame, last frame + 1) and its mean log-probability.
    `windows` gives the frames each token is allowed on, which keeps long recordings fast.
    """
    frames, count = len(logp), len(tokens)
    # States alternate: blank, token 0, blank, token 1, ..., blank
    symbols = np.full(2 * count + 1, blank)
    symbols[1::2] = tokens
    first, last = np.zeros(len(symbols), dtype=np.int64), np.full(len(symbols), frames, dtype=np.int64)
    if windows is not None:
        # running max/min keep the limits in order, so the active states are one block
        low = np.maximum.accumulate([w[0] for w in windows])
        high = np.minimum.accumulate([w[1] for w in windows][::-1])[::-1]
        first[1::2], last[1::2] = low, high
        first[2::2], last[:-1:2] = low, high  # a blank lives next to its tokens
    may_skip = np.zeros(len(symbols), dtype=bool)  # token to next token without a blank
    may_skip[3::2] = symbols[3::2] != symbols[1:-2:2]

    score = np.full(len(symbols), -np.inf)
    score[0] = 0.0  # before the first frame; token 0 is reached by "advance"
    steps: list[tuple[int, np.ndarray]] = []
    for t in range(frames):
        a = int(np.searchsorted(last, t, side="right"))
        b = int(np.searchsorted(first, t, side="right"))
        if a >= b:
            raise ValueError("the text cannot be placed on this audio")
        stay = score[a:b]
        advance = np.concatenate([score[max(a - 1, 0) : b - 1] if a else np.r_[-np.inf, score[: b - 1]]])
        skip = np.full(b - a, -np.inf)
        start = max(a, 2)
        if start < b:
            skip[start - a :] = np.where(may_skip[start:b], score[start - 2 : b - 2], -np.inf)
        options = np.stack([stay, advance, skip])
        step = options.argmax(axis=0)
        best = options[step, np.arange(b - a)] + logp[t, symbols[a:b]]
        score = np.full(len(symbols), -np.inf)
        score[a:b] = best
        steps.append((a, step.astype(np.int8)))

    state = len(symbols) - 1 if count == 0 or score[-1] >= score[-2] else len(symbols) - 2
    if not np.isfinite(score[state]):
        raise ValueError("the text cannot be placed on this audio")
    starts, ends, sums = [0] * count, [0] * count, [0.0] * count
    for t in range(frames - 1, -1, -1):
        if state % 2:
            k = state // 2
            ends[k] = ends[k] or t + 1
            starts[k] = t
            sums[k] += logp[t, symbols[state]]
        a, step = steps[t]
        state -= int(step[state - a])
    spans = list(zip(starts, ends))
    return spans, [s / (b - a) for s, (a, b) in zip(sums, spans)]


def sentence_times(spoken: Sequence[tuple[float, float]], total: float, pad: float = 0.2) -> list[tuple[float, float]]:
    """Clip times from spoken times: up to `pad` seconds of silence each side, split evenly if short."""
    times = []
    for i, (start, end) in enumerate(spoken):
        before = (spoken[i - 1][1] + start) / 2 if i else 0.0
        after = (end + spoken[i + 1][0]) / 2 if i + 1 < len(spoken) else total
        times.append((round(max(start - pad, before), 3), round(min(end + pad, after), 3)))
    return times


STAR = -1  # matches any sound; align_recording gives it its own column


def text_to_tokens(text: str, vocab: dict[str, int], romanize: Callable[[str], str]) -> list[int]:
    """Sounds of the text in Latin letters. Numbers become STAR: they may be read in Hindi or English."""
    tokens = []
    for word in normalize_text(text).split():
        letters = [vocab[c] for c in romanize(word).lower() if c in vocab]
        tokens += letters or [STAR]
    return tokens


@dataclass(frozen=True)
class Aligned:
    id: str
    start: float  # when the sentence is really spoken, in seconds
    end: float
    score: float  # mean log-probability of its sounds; low means the audio does not match the text


def align_recording(logp: np.ndarray, rows: Sequence[dict], vocab, romanize, slack: float = 5.0) -> list[Aligned]:
    """Place every sentence of one recording. Each may move up to `slack` seconds from its given time.

    Sentences with no letters are left out.
    """
    logp = np.concatenate([logp, np.zeros((len(logp), 1), dtype=logp.dtype)], axis=1)
    star = logp.shape[1] - 1
    tokens, windows, owner = [], [], []
    for i, row in enumerate(rows):
        low = max(0, int((row["start"] - slack) * FRAMES_PER_SECOND))
        high = min(len(logp), int((row["end"] + slack) * FRAMES_PER_SECOND))
        for token in text_to_tokens(row["text"], vocab, romanize):
            tokens.append(star if token == STAR else token)
            windows.append((low, high))
            owner.append(i)
    spans, scores = align_tokens(logp, tokens, windows)
    result = []
    for i, row in enumerate(rows):
        mine = [k for k, o in enumerate(owner) if o == i]
        sounds = [scores[k] for k in mine if tokens[k] != star]
        if sounds:
            start, end = spans[mine[0]][0], spans[mine[-1]][1]
            result.append(Aligned(row["id"], start / FRAMES_PER_SECOND, end / FRAMES_PER_SECOND, float(np.mean(sounds))))
    return result


def load_aligner(model_id: str = "MahmoudAshraf/mms-300m-1130-forced-aligner"):
    """Returns (audio -> log-probabilities, vocab, romanize). The model is CC BY-NC 4.0; we only use it to find times."""
    import torch
    import uroman
    from transformers import AutoTokenizer, Wav2Vec2ForCTC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device).eval()
    roman = uroman.Uroman()
    window, context, hop = 30 * 16000, 2 * 16000, 320

    def log_probabilities(audio: np.ndarray) -> np.ndarray:
        parts = []
        for start in range(0, len(audio), window):
            left = max(0, start - context)
            piece = audio[left : start + window + context]
            piece = np.pad(piece, (0, 400))  # the model drops a frame at the end
            piece = (piece - piece.mean()) / (piece.std() + 1e-7)
            with torch.inference_mode():
                logits = model(torch.from_numpy(piece)[None].to(device)).logits[0].float()
            wanted = int(np.ceil(min(window, len(audio) - start) / hop))
            skip = (start - left) // hop
            parts.append(logits.log_softmax(-1)[skip : skip + wanted].cpu().numpy())
        return np.concatenate(parts)

    letters = {k: v for k, v in AutoTokenizer.from_pretrained(model_id).get_vocab().items() if len(k) == 1}
    return log_probabilities, letters, lambda word: roman.romanize_string(word, lcode="hin")
