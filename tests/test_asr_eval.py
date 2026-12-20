import json

import numpy as np
import pytest
import soundfile as sf

from evaluation.asr_eval import read_hypotheses, score, to_text, transcribe_manifest, whisper
from evaluation.metrics import bootstrap_ci, wer


@pytest.fixture
def corpus(tmp_path):
    # one 60 s recording whose sample values say which second they belong to
    samples = np.repeat(np.arange(60) / 100, 16000).astype(np.float32)
    sf.write(tmp_path / "rec.wav", samples, 16000, subtype="FLOAT")
    rows = [
        {"id": "a", "audio_path": "rec.wav", "start": 0.0, "end": 2.0, "duration": 2.0, "text": "x"},
        {"id": "b", "audio_path": "rec.wav", "start": 5.0, "end": 10.0, "duration": 5.0, "text": "y"},
        {"id": "c", "audio_path": "rec.wav", "start": 20.0, "end": 57.0, "duration": 37.0, "text": "z"},
    ]
    return tmp_path, rows


class FakeModel:
    """Writes down the second each clip starts at and its length."""

    def __init__(self, fail_after=None):
        self.batches, self.fail_after = [], fail_after

    def __call__(self, clips):
        if self.fail_after is not None and len(self.batches) >= self.fail_after:
            raise RuntimeError("session ended")
        self.batches.append(len(clips))
        return [f"{round(float(c[0]) * 100)}+{len(c) // 16000}" for c in clips]


def test_every_clip_is_cut_from_the_right_place(corpus):
    folder, rows = corpus
    transcribe_manifest(rows[:2], folder, FakeModel(), folder / "out.jsonl", batch_size=2)
    assert read_hypotheses(folder / "out.jsonl") == {"a": "0+2", "b": "5+5"}


def test_clip_over_30_seconds_is_split_so_no_speech_is_cut_off(corpus):
    folder, rows = corpus
    transcribe_manifest(rows, folder, FakeModel(), folder / "out.jsonl", batch_size=2)
    assert read_hypotheses(folder / "out.jsonl")["c"] == "20+30 50+7"


def test_an_interrupted_run_continues_where_it_stopped(corpus):
    folder, rows = corpus
    out = folder / "out.jsonl"
    with pytest.raises(RuntimeError):
        transcribe_manifest(rows, folder, FakeModel(fail_after=1), out, batch_size=1)
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"id": "a", "te')  # the session died in the middle of a line
    again = FakeModel()
    transcribe_manifest(rows, folder, again, out, batch_size=1)
    assert set(read_hypotheses(out)) == {"a", "b", "c"}
    assert sum(again.batches) < 4  # the finished clip was not done again


def test_damage_in_the_middle_of_the_file_is_an_error(tmp_path):
    (tmp_path / "o.jsonl").write_text('{"id": "a", "te\n{"id": "b", "text": "x"}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_hypotheses(tmp_path / "o.jsonl")


def test_score_matches_text_by_id_and_reports_all_three_metrics():
    rows = [
        {"id": "a", "audio_path": "r1.wav", "text": "click करें"},
        {"id": "b", "audio_path": "r2.wav", "text": "file खोलें"},
    ]
    result = score(rows, {"b": "file खोलें", "a": "क्लिक करें"}, {"क्लिक": "click"})
    assert result["wer"]["rate"] == 0.25
    assert result["t_wer"]["rate"] == 0.0
    assert result["cer"]["rate"] > 0
    assert len(result["wer"]["ci95"]) == 2
    assert result["utterances"] == 2


def test_score_refuses_a_partly_finished_run():
    with pytest.raises(ValueError, match="1 of 2"):
        score([{"id": "a", "audio_path": "r", "text": "x"}, {"id": "b", "audio_path": "r", "text": "x"}], {"a": "x"}, {})


def test_confidence_interval_resamples_whole_recordings():
    refs, hyps = ["a b"] * 40, ["a b"] * 20 + ["x y"] * 20
    same = bootstrap_ci(refs, hyps, ["g1"] * 40, wer)
    assert same == (0.5, 0.5)  # one recording: nothing to resample
    low, high = bootstrap_ci(refs, hyps, [f"g{i // 4}" for i in range(40)], wer)
    assert 0.1 < low < 0.5 < high < 0.9
    assert (low, high) == bootstrap_ci(refs, hyps, [f"g{i // 4}" for i in range(40)], wer)


def test_batch_with_a_no_speech_clip_is_still_turned_into_text():
    # transformers adds an empty (float) tensor for such a clip, which makes the whole batch float
    torch = pytest.importorskip("torch")
    tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor([7, 8]), torch.tensor([])], batch_first=True)
    tokens = tokens.to(torch.get_default_dtype())

    class Processor:
        def batch_decode(self, ids, skip_special_tokens):
            return [" ".join(chr(i) for i in row.tolist()) for row in ids]

    assert len(to_text(Processor(), tokens)) == 2


@pytest.mark.slow
@pytest.mark.parametrize("options", [{}, {"timestamps": False}, {"timestamps": False, "safeguards": False}])
def test_real_whisper_handles_a_batch_that_contains_silence(options):
    hello, _ = sf.read("tests/fixtures/hello.wav", dtype="float32")
    texts = whisper("openai/whisper-small", language="en", **options)([hello, np.zeros(32000, dtype=np.float32)])
    assert len(texts) == 2
    assert texts[0].strip()
