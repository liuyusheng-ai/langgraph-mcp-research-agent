import json

import pytest

from eval import compare


@pytest.fixture(scope="module")
def rows():
    return json.loads(compare.RESULTS.read_text(encoding="utf-8"))["rows"]


def test_sign_flip_matches_a_hand_count():
    # Three questions, all better with the Planner: only +++ and --- are this extreme, 2 of 8.
    assert compare.sign_flip_p([(1, 0, 1)] * 3) == 0.25
    # A tied question adds no information.
    assert compare.sign_flip_p([(1, 0, 1)] * 3 + [(2, 2, 4)]) == 0.25
    assert compare.sign_flip_p([(1, 1, 3)]) == 1.0


def test_difference_weighs_key_points_and_changes_sign_when_runs_are_swapped():
    pairs = [(3, 1, 4), (0, 1, 1)]
    assert compare.difference(pairs) == pytest.approx(20.0)
    assert compare.difference([(b, a, n) for a, b, n in pairs]) == pytest.approx(-20.0)


def test_published_numbers_come_from_the_archive(rows):
    factual = compare.load_pairs(rows, {"factual"})
    comparative = compare.load_pairs(rows, {"comparative"})
    assert (len(factual), sum(n for *_, n in factual)) == (15, 68)
    assert (len(comparative), sum(n for *_, n in comparative)) == (10, 45)
    assert round(compare.difference(factual), 1) == 11.8
    assert round(compare.difference(comparative), 1) == -4.4
    assert [round(v, 1) for v in compare.interval(factual)] == [1.4, 22.5]
    assert round(compare.sign_flip_p(factual), 3) == 0.098
    assert round(compare.sign_flip_p(comparative), 2) == 0.77


def test_runs_with_different_questions_are_not_compared(rows):
    shifted = {"planner": rows["planner"], "no_planner": rows["no_planner"][1:] + rows["no_planner"][:1]}
    with pytest.raises(ValueError, match="配对"):
        compare.load_pairs(shifted, {"factual"})
