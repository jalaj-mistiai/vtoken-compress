"""Decoding rules that must match the model's own, written once.

The harness decodes by hand (see model.py: generate() discards position
ids), so every sampling rule the stock path applies has to be reimplemented
here or the two paths are not comparable.

So far that is one rule: the repetition penalty. It matters more than it
sounds. Qwen2.5-VL-3B ships with a penalty of 1.05 in its generation
config; running at 1.0 instead left 13% of answers looping until the token
limit under a chain-of-thought prompt, against 4% at the shipped value.

The function is written to work on a numpy array or a torch tensor, so the
tests pin the behaviour of the code the GPU actually runs rather than a
copy of it.
"""

from __future__ import annotations


def apply_repetition_penalty(logits, token_ids, penalty: float):
    """Discourage tokens that already appear in the sequence. In place.

    This is the rule transformers applies (RepetitionPenaltyLogitsProcessor):
    a positive score is DIVIDED by the penalty, a negative score is
    MULTIPLIED by it. Both move the token towards being less likely, which
    a single division would not do once a score is negative.

    token_ids is everything the model has seen or produced so far: the
    prompt and the tokens generated. Repeats make no difference; a token is
    penalised once however often it occurs.
    """
    if penalty == 1.0:
        return logits
    if penalty <= 0:
        raise ValueError(f"repetition penalty must be > 0, got {penalty}")
    ids = sorted({int(t) for t in token_ids})
    if not ids:
        return logits
    seen = logits[ids]
    positive = seen > 0
    logits[ids] = seen / penalty * positive + seen * penalty * (~positive)
    return logits
