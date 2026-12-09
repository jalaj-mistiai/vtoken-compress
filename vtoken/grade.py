"""Graders: turn a generated string into right/wrong.

Programmatic only. No model judges anything here -- a verifier cannot be
flattered the way a learned reward model can, and the whole measurement
rests on the grader being boring and predictable.

Grading is where silent bias enters a study. A grader that is stricter on
long answers will make compression look worse than it is, because
compressed models ramble. Hence `Normalized` and `YesNo`, and hence the
sweep recording the raw prediction next to the verdict so any grading
decision can be re-litigated from results.csv without re-running the GPU.
"""

from __future__ import annotations

import re
import string
from abc import ABC, abstractmethod

ARTICLES = {"a", "an", "the"}

AFFIRMATIVE = {"yes", "yeah", "yep", "true", "correct", "affirmative"}
NEGATIVE = {"no", "nope", "false", "incorrect", "negative"}

_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12,
}


class Grader(ABC):
    """Decides whether a prediction matches the expected answer."""

    name: str = "base"

    @abstractmethod
    def correct(self, predicted: str, expected: str) -> bool:
        """True if predicted counts as the expected answer."""

    def grade(self, sample, predicted: str) -> bool:
        """Grade against a whole Sample. The sweep calls this.

        Most graders only need the expected answer. One that needs more
        (the list of options, say) overrides this and reads sample.meta.
        """
        return self.correct(predicted, sample.answer)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{self.name}>"


class ExactMatch(Grader):
    """Byte-for-byte after stripping. Strictest, least forgiving."""

    name = "exact"

    def correct(self, predicted: str, expected: str) -> bool:
        return predicted.strip() == expected.strip()


class Normalized(Grader):
    """Lowercase, drop punctuation and articles, collapse whitespace.

    The default for open-ended answers.
    """

    name = "normalized"

    def correct(self, predicted: str, expected: str) -> bool:
        return normalize(predicted) == normalize(expected)


class Contains(Grader):
    """Expected answer appears anywhere in the prediction.

    Use only when the model is allowed to explain itself. It is the most
    permissive grader here and will flatter every configuration equally --
    which is fine for a comparison, misleading as an absolute number.
    """

    name = "contains"

    def correct(self, predicted: str, expected: str) -> bool:
        return normalize(expected) in normalize(predicted)


class YesNo(Grader):
    """Maps either side onto yes / no / unknown, then compares.

    Handles "Yes, a worker is on the ladder." against "yes". Falls back to
    normalized comparison when the expected answer is not a yes/no.
    """

    name = "yesno"

    def __init__(self) -> None:
        self._fallback = Normalized()

    def correct(self, predicted: str, expected: str) -> bool:
        exp = polarity(expected)
        if exp is None:
            return self._fallback.correct(predicted, expected)
        return polarity(predicted) == exp


class NumericMatch(Grader):
    """For COUNT questions. Reads the first number, digits or words."""

    name = "numeric"

    def __init__(self) -> None:
        self._fallback = Normalized()

    def correct(self, predicted: str, expected: str) -> bool:
        exp = first_number(expected)
        if exp is None:
            return self._fallback.correct(predicted, expected)
        return first_number(predicted) == exp


class MultipleChoice(Grader):
    """For lettered options. Reads which option the model picked.

    Rule-based only. The benchmark's own scorer falls back to an LLM
    judge when no rule matches; this one does not (SPEC-004 clause 5), so
    an answer no rule can read counts as WRONG. `extract_choice` is public
    so the share of unreadable answers can be reported next to the score.
    """

    name = "mc"

    def correct(self, predicted: str, expected: str) -> bool:
        letter = expected.strip()[:1].upper()
        text = expected.strip()[1:].lstrip(".) ").strip()
        options = {letter: text} if text else {}
        return extract_choice(predicted, options) == letter

    def grade(self, sample, predicted: str) -> bool:
        options = sample.meta.get("options") or {}
        return extract_choice(predicted, options) == sample.answer.strip()[:1].upper()


# --------------------------------------------------------------------------
# helpers -- plain functions so tests can hit them directly
# --------------------------------------------------------------------------


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [w for w in text.split() if w not in ARTICLES]
    return " ".join(words)


def polarity(text: str) -> bool | None:
    """True / False / None for an answer's yes-ness."""
    words = normalize(text).split()
    if not words:
        return None
    for w in words[:3]:  # the verdict is at the front or it is not a verdict
        if w in AFFIRMATIVE:
            return True
        if w in NEGATIVE:
            return False
    return None


def first_number(text: str) -> int | None:
    m = re.search(r"-?\d+", text)
    if m:
        return int(m.group())
    for w in normalize(text).split():
        if w in _NUM_WORDS:
            return _NUM_WORDS[w]
    return None


_LEAD_IN = re.compile(
    r"^(?:the\s+)?(?:best\s+|correct\s+|final\s+)?(?:answer|option|choice)"
    r"(?:\s+is)?\s*:?\s*",
    re.I,
)
_TAGGED = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
_LETTER_FIRST = re.compile(r"^\(([A-H])\)|^([A-H])(?=[.):,]|\s*$)")
_LETTER_THEN_TEXT = re.compile(r"^([A-H])\s+(.+)$", re.S)
_LETTER_LATER = re.compile(
    r"\b(?:[Aa]nswer|[Oo]ption|[Cc]hoice)(?:\s+is)?\s*:?\s*\(?([A-H])\)?"
    r"(?=[.):,;]|\s*$)"
)


def extract_choice(predicted: str, options: dict[str, str] | None = None) -> str | None:
    """Which lettered option a model answer picks, or None if unreadable.

    Tried in order, first hit wins:
      1. the answer starts with a letter      "B", "B.", "(B)", "B) right"
      2. a letter followed by its own text    "B right to left"
      3. a letter named later                 "I think the answer is B."
      4. exactly one option's text is quoted  "right to left"

    The letter must be a capital on its own. "A person is running" is not
    read as option A.
    """
    options = options or {}
    text = predicted.strip()
    tagged = _TAGGED.search(text)
    if tagged:
        text = tagged.group(1).strip()
    text = _LEAD_IN.sub("", text, count=1).strip()

    m = _LETTER_FIRST.match(text)
    if m:
        return m.group(1) or m.group(2)

    m = _LETTER_THEN_TEXT.match(text)
    if m and m.group(1) in options:
        if normalize(m.group(2)).startswith(normalize(options[m.group(1)])):
            return m.group(1)

    m = _LETTER_LATER.search(text)
    if m:
        return m.group(1)

    said = normalize(text)
    hits = {k: normalize(v) for k, v in options.items() if normalize(v) and normalize(v) in said}
    # "left" inside "left to right" is one mention, not two
    hits = {
        k: v for k, v in hits.items()
        if not any(v != other and v in other for other in hits.values())
    }
    if len(hits) == 1:
        return next(iter(hits))
    return None


REGISTRY: dict[str, type[Grader]] = {
    ExactMatch.name: ExactMatch,
    Normalized.name: Normalized,
    Contains.name: Contains,
    YesNo.name: YesNo,
    NumericMatch.name: NumericMatch,
    MultipleChoice.name: MultipleChoice,
}


def grader_for(sample) -> Grader:
    """The grader a sample asks for in its manifest, else the qtype default.

    A benchmark manifest names its grader ("mc", "yesno") in meta, so one
    file can be graded correctly without a command-line flag.
    """
    named = sample.meta.get("grader") if isinstance(sample.meta, dict) else None
    if named:
        if named not in REGISTRY:
            raise KeyError(f"sample {sample.sample_id} asks for unknown grader {named!r}")
        return REGISTRY[named]()
    return default_for(sample.qtype)


def default_for(qtype) -> Grader:
    """Sensible grader per question type."""
    from .types import QType

    return {
        QType.COUNT: NumericMatch(),
        QType.OBJECT: YesNo(),
        QType.SPATIAL: YesNo(),
        QType.TEMPORAL: YesNo(),
    }.get(qtype, Normalized())
