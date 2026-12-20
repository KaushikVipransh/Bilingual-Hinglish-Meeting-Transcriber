import itertools

import numpy as np
import pytest

from training.align import STAR, align_tokens, sentence_times, text_to_tokens

BLANK = 0


def emission(frames, vocab=5, strong=0.9):
    """Log-probabilities where each frame clearly says the given symbol."""
    p = np.full((len(frames), vocab), (1 - strong) / (vocab - 1))
    p[np.arange(len(frames)), frames] = strong
    return np.log(p)


def test_finds_where_each_token_was_said():
    spans, _ = align_tokens(emission([0, 0, 1, 1, 0, 2, 0, 0, 3, 3, 3, 0]), [1, 2, 3])
    assert spans == [(2, 4), (5, 6), (8, 11)]


def test_repeated_token_needs_a_gap_between_the_two():
    spans, _ = align_tokens(emission([1, 1, 0, 1, 0]), [1, 1])
    assert spans == [(0, 2), (3, 4)]


def test_score_is_low_when_the_text_was_not_said():
    frames = [0, 1, 0, 2, 0, 3, 0]
    _, right = align_tokens(emission(frames), [1, 2, 3])
    _, wrong = align_tokens(emission(frames), [4, 4, 4])
    assert np.mean(right) > -0.2 > -2 > np.mean(wrong)


def test_matches_brute_force_on_random_input():
    rng = np.random.default_rng(0)

    def collapse(path):
        out = [k for k, _ in itertools.groupby(path)]
        return [k for k in out if k != BLANK]

    for _ in range(25):
        logp = np.log(rng.dirichlet(np.ones(3), size=6))
        tokens = list(rng.integers(1, 3, size=2))
        best = max(
            sum(logp[t, s] for t, s in enumerate(path))
            for path in itertools.product(range(3), repeat=6)
            if collapse(path) == tokens
        )
        spans, _ = align_tokens(logp, tokens)
        said = np.zeros(6, dtype=int)
        for token, (a, b) in zip(tokens, spans):
            said[a:b] = token
        assert sum(logp[t, s] for t, s in enumerate(said)) == pytest.approx(best)


def test_window_limits_how_far_a_token_may_move():
    frames = [0] * 40
    frames[5], frames[30] = 1, 1  # the same word is said twice; the text means the second one
    spans, _ = align_tokens(emission(frames), [1], windows=[(20, 40)])
    assert spans == [(30, 31)]


def test_text_that_cannot_fit_is_an_error():
    with pytest.raises(ValueError, match="cannot"):
        align_tokens(emission([1, 0]), [1, 2, 3])


def test_sentence_times_add_a_little_silence_but_never_overlap():
    # sentence A spoken 1.0-2.0 s, B 2.1-3.0 s, C 5.0-6.0 s
    times = sentence_times([(1.0, 2.0), (2.1, 3.0), (5.0, 6.0)], total=6.1, pad=0.2)
    assert times == [(0.8, 2.05), (2.05, 3.2), (4.8, 6.1)]


def test_text_becomes_sounds_and_numbers_match_anything():
    vocab = {"<blank>": 0, "s": 1, "a": 2, "v": 3, "e": 4}
    # "42" could be read out in Hindi or English, so it may match any sound
    assert text_to_tokens("Save, 42 सव", vocab, romanize=lambda w: {"सव": "sav"}.get(w, w)) == [1, 2, 3, 4, STAR, 1, 2, 3]
    assert text_to_tokens("* ।", vocab, romanize=str) == []
