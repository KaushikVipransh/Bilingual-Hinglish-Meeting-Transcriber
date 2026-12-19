import numpy as np
import pytest

from evaluation.metrics import cer, load_mapping, t_wer, wer

MAP = {"क्लिक": "click", "विंडो": "window", "विन्डो": "window", "राइट": "right"}


def test_wer_counts_one_substitution_one_deletion_one_insertion():
    # ref: a b c d | hyp: a X d e  -> b→X, c deleted, e inserted = 3 errors / 4 words
    r = wer(["a b c d"], ["a x d e"])
    assert (r.errors, r.reference_length, r.rate) == (3, 4, 0.75)


def test_wer_is_pooled_over_the_corpus_not_averaged_per_sentence():
    # 1 error in 1 word and 0 errors in 9 words: pooled 10%, averaged it would be 50%
    assert wer(["a", "b c d e f g h i j"], ["x", "b c d e f g h i j"]).rate == 0.1


def test_wer_ignores_case_and_punctuation():
    assert wer(["Window खोलें।"], ["window खोलें"]).errors == 0


def test_empty_hypothesis_counts_every_word_as_an_error():
    assert wer(["a b c"], [""]).rate == 1.0


def test_wer_can_exceed_one_when_text_is_invented():
    assert wer(["a"], ["a b c d"]).rate == 3.0


def test_cer_counts_characters_including_spaces():
    r = cer(["ab cd"], ["ab cx"])
    assert (r.errors, r.reference_length) == (1, 5)


def test_t_wer_accepts_an_english_word_written_in_devanagari():
    ref, hyp = ["window पर click करें"], ["विंडो पर क्लिक करें"]
    assert wer(ref, hyp).errors == 2
    assert t_wer(ref, hyp, MAP).errors == 0


def test_t_wer_also_accepts_the_reverse_script_choice():
    assert t_wer(["क्लिक करें"], ["click करें"], MAP).errors == 0


def test_t_wer_still_counts_a_wrong_word():
    assert t_wer(["window खोलें"], ["क्लिक खोलें"], MAP).errors == 1


def test_t_wer_does_not_treat_two_english_words_as_equal_because_they_sound_alike():
    assert t_wer(["right"], ["write"], MAP).errors == 1


def test_t_wer_accepts_two_devanagari_spellings_of_one_english_word():
    assert t_wer(["विंडो खोलें"], ["विन्डो खोलें"], MAP).errors == 0


def test_mapping_file_is_read_and_matches_whatever_the_spelling_variant(tmp_path):
    path = tmp_path / "map.txt"  # same layout as hin2engwords.txt: Devanagari, space, English
    path.write_text("क्लिक click\nएड़ड्रेस Address\n\n", encoding="utf-8")
    mapping = load_mapping(path)
    assert mapping == {"क्लिक": "click", "एडड्रेस": "address"}  # nukta dropped, lowercase
    assert t_wer(["address"], ["एड़ड्रेस"], mapping).errors == 0


def test_mapping_file_keeps_the_first_entry_like_the_official_script(tmp_path):
    path = tmp_path / "map.txt"
    path.write_text("राइट right\nराइट write\n", encoding="utf-8")
    assert load_mapping(path) == {"राइट": "right"}


def test_mapping_line_without_an_english_word_is_an_error(tmp_path):
    path = tmp_path / "map.txt"
    path.write_text("क्लिक click\nराइट\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_mapping(path)


def test_words_invented_where_nothing_was_said_count_as_errors():
    r = wer(["", "a b"], ["x y z", "a b"])
    assert (r.errors, r.reference_length) == (3, 2)


def test_different_number_of_sentences_is_an_error():
    with pytest.raises(ValueError, match="2 references but 1 hypotheses"):
        wer(["a", "b"], ["a"])


def test_no_reference_words_is_an_error():
    with pytest.raises(ValueError, match="no reference"):
        wer(["।"], ["a"])


def test_distance_matches_a_plain_textbook_implementation():
    def plain(a, b):
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, row[0] = row[0], i
            for j, y in enumerate(b, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
        return row[-1]

    rng = np.random.default_rng(0)
    for _ in range(200):
        a = list(rng.choice(list("abcd"), rng.integers(1, 12)))
        b = list(rng.choice(list("abcd"), rng.integers(0, 12)))
        assert wer([" ".join(a)], [" ".join(b)]).errors == plain(a, b)
