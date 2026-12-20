import json

import numpy as np
import pytest
import soundfile as sf

from training.mucs import Utterance, correct_times, problem, read_kaldi, split_validation, summarize, write_manifest


def utt(i=0, rec="recA", start=0.0, end=5.0, text="इस tutorial में आपका स्वागत है", speaker="s1"):
    return Utterance(id=f"u{i}", recording=rec, speaker=speaker, start=start, end=end, text=text)


@pytest.fixture
def kaldi_dir(tmp_path):
    t = tmp_path / "transcripts"
    t.mkdir()
    (t / "segments").write_text("u0 recA 0.0 2.5\nu1 recA 2.5 4.0\n", encoding="utf-8")
    (t / "text").write_text("u0 लिबर ऑफिस impress\nu1 file खोलें\n", encoding="utf-8")
    (t / "utt2spk").write_text("u0 s1\nu1 s1\n", encoding="utf-8")
    (t / "wav.scp").write_text("recA recA.wav\n", encoding="utf-8")
    sf.write(tmp_path / "recA.wav", np.zeros(16000 * 4, dtype=np.float32), 16000)
    return tmp_path


def test_read_kaldi_joins_text_timing_and_speaker(kaldi_dir):
    utts = read_kaldi(kaldi_dir)
    assert [u.id for u in utts] == ["u0", "u1"]
    assert utts[0].text == "लिबर ऑफिस impress"
    assert (utts[1].recording, utts[1].speaker, utts[1].start, utts[1].end) == ("recA", "s1", 2.5, 4.0)


def test_read_kaldi_also_reads_the_blind_test_layout(kaldi_dir):
    (kaldi_dir / "transcripts").rename(kaldi_dir / "files")
    (kaldi_dir / "files" / "text").write_text("u0 file खोलें\nu1\n", encoding="utf-8")
    assert [u.text for u in read_kaldi(kaldi_dir)] == ["file खोलें", ""]  # some blind references are empty


def test_read_kaldi_reports_segment_without_text(kaldi_dir):
    (kaldi_dir / "transcripts" / "text").write_text("u0 only one\n", encoding="utf-8")
    with pytest.raises(ValueError, match="u1"):
        read_kaldi(kaldi_dir)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, None),
        ({"text": "  "}, "empty_text"),
        ({"end": 0.2, "text": "हाँ"}, "too_short"),
        ({"end": 41.0, "text": "शब्द " * 60}, "too_long"),
        ({"end": 13.0, "text": "syntax1:"}, "text_too_short_for_audio"),
        ({"end": 1.0, "text": "डॉक्युमेन्ट्स को प्रिंट करना सीखेंगे"}, "text_too_long_for_audio"),
    ],
)
def test_problem_names_why_an_utterance_is_unusable(kwargs, expected):
    assert problem(utt(**kwargs)) == expected


def test_validation_split_never_shares_a_recording_with_training():
    utts = [utt(i, rec=f"rec{i // 10}") for i in range(400)]
    train, val = split_validation(utts, fraction=0.05, seed=13)
    assert not {u.recording for u in train} & {u.recording for u in val}
    assert len(train) + len(val) == 400
    assert 0.04 <= sum(u.duration for u in val) / sum(u.duration for u in utts) <= 0.10


def test_validation_split_is_repeatable_whatever_the_input_order():
    utts = [utt(i, rec=f"rec{i // 10}") for i in range(400)]
    a = {u.id for u in split_validation(utts, seed=13)[1]}
    b = {u.id for u in split_validation(utts[::-1], seed=13)[1]}
    assert a == b


def test_manifest_has_one_readable_json_line_per_utterance(tmp_path):
    out = tmp_path / "train.jsonl"
    write_manifest([utt()], "train", "train", out)
    raw = out.read_text(encoding="utf-8")
    assert "इस tutorial" in raw
    assert json.loads(raw) == {
        "id": "u0", "audio_path": "train/recA.wav", "start": 0.0, "end": 5.0, "duration": 5.0,
        "text": "इस tutorial में आपका स्वागत है", "speaker": "s1", "split": "train",
    }


def test_summary_counts_hours_and_word_scripts():
    s = summarize([utt(end=1800.0, text="file खोलें")])
    assert s["utterances"] == 1 and s["recordings"] == 1
    assert s["hours"] == 0.5
    assert s["devanagari_word_pct"] == 50.0 and s["latin_word_pct"] == 50.0


def test_corrected_times_replace_the_given_ones_and_mismatches_are_dropped():
    utts = [utt(0), utt(1), utt(2), utt(3)]
    times = {
        "u0": {"start": 0.4, "end": 5.7, "score": -0.5},
        "u1": {"start": 5.7, "end": 9.0, "score": -3.0},  # the audio does not say this text
        "u2": {"start": 9.0, "end": 45.0, "score": -0.5},  # now longer than Whisper's window
    }
    kept, removed = correct_times(utts, times, min_score=-2.5)
    assert [(u.id, u.start, u.end, u.text) for u in kept] == [("u0", 0.4, 5.7, utts[0].text)]
    assert removed == {"text_does_not_match_audio": 1, "too_long": 1, "not_aligned": 1}
