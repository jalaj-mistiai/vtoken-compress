"""The decoding rules the hand-written loop must share with generate()."""

from __future__ import annotations

import numpy as np
import pytest

from vtoken.decoding import apply_repetition_penalty


def logits(*values) -> np.ndarray:
    return np.array(values, dtype=np.float64)


def test_a_penalty_of_one_changes_nothing():
    before = logits(3.0, -2.0, 0.5)
    after = apply_repetition_penalty(before.copy(), [0, 1, 2], 1.0)
    assert (after == before).all()


def test_no_seen_tokens_changes_nothing():
    before = logits(3.0, -2.0)
    assert (apply_repetition_penalty(before.copy(), [], 1.05) == before).all()


def test_positive_scores_are_divided_and_negative_multiplied():
    out = apply_repetition_penalty(logits(4.0, -4.0), [0, 1], 2.0)
    assert out[0] == pytest.approx(2.0)    # divided: less likely
    assert out[1] == pytest.approx(-8.0)   # multiplied: also less likely


def test_both_directions_lower_the_score():
    """The reason for the two cases: dividing a negative score raises it."""
    for value in (5.0, -5.0, 0.1, -0.1):
        out = apply_repetition_penalty(logits(value), [0], 1.5)
        assert out[0] < value


def test_unseen_tokens_are_untouched():
    out = apply_repetition_penalty(logits(4.0, 9.0, -1.0), [0, 2], 2.0)
    assert out[1] == 9.0


def test_a_repeated_token_is_penalised_once():
    once = apply_repetition_penalty(logits(4.0), [0], 1.5)
    many = apply_repetition_penalty(logits(4.0), [0, 0, 0, 0], 1.5)
    assert once[0] == pytest.approx(many[0])


def test_zero_stays_zero():
    assert apply_repetition_penalty(logits(0.0), [0], 2.0)[0] == 0.0


def test_the_penalty_can_change_the_chosen_token():
    """What the whole thing is for: a repeated token stops winning."""
    scores = logits(10.0, 9.0)
    assert scores.argmax() == 0
    assert apply_repetition_penalty(scores.copy(), [0], 1.5).argmax() == 1


def test_a_penalty_below_one_is_still_applied():
    out = apply_repetition_penalty(logits(4.0), [0], 0.5)
    assert out[0] == pytest.approx(8.0)


def test_a_penalty_of_zero_or_less_is_rejected():
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            apply_repetition_penalty(logits(1.0), [0], bad)


def test_ids_may_be_any_integer_like():
    out = apply_repetition_penalty(logits(4.0, 4.0), np.array([0]), 2.0)
    assert out[0] == pytest.approx(2.0) and out[1] == 4.0
