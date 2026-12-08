"""Answer scoring used by eval/answer_probe.py (M7)."""
import pytest

from eval.answer_probe import f1, final_number, normalize_answer, score


@pytest.mark.parametrize("text, n", [
    ("3 + 4 = 7. The answer is 1,250.", 1250.0),
    ("He makes $18 every day.", 18.0),
    ("The answer is $70,000. Check: 2 + 2 = 4", 70000.0),     # "answer is" wins over the last number
    ("It is -3.5 degrees", -3.5),
    ("no number here", None),
])
def test_final_number(text, n):
    assert final_number(text) == n


def test_squad_normalisation_and_f1():
    assert normalize_answer("The  Ansonia, Hotel!") == "ansonia hotel"
    assert f1("The Ansonia Hotel", "Ansonia Hotel") == 1.0
    assert f1("Paris, France", "Paris") == pytest.approx(2 / 3)
    assert f1("Berlin", "Paris") == 0.0


def test_score_per_dataset():
    assert score("gsm8k", "so The answer is 18.", ["18"]) == 1.0
    assert score("gsm8k", "The answer is 17.", ["18"]) == 0.0
    assert score("longbench", "Paris", ["London", "Paris"]) == 1.0
    assert score("hotpotqa", "a minor basilica", ["a minor basilica"]) == 1.0


def test_contains_separates_long_right_answers_from_wrong_ones():
    from eval.answer_probe import contains
    assert contains("It has the status of a minor basilica.", ["a minor basilica"]) == 1.0
    assert contains("Folkets Hus", ["Folkets"]) == 1.0
    assert contains("Mossadegh", ["Mossad"]) == 0.0          # whole words only
    assert contains("It is Berlin.", ["Paris"]) == 0.0
