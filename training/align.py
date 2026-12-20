"""Find when each sentence of a recording was really spoken (CTC forced alignment).

The MUCS training times are rounded to whole seconds, so clips often cut words at the edges.
"""

from typing import Sequence

import numpy as np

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
