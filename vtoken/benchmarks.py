"""Research benchmarks, converted into this repo's own manifest format.

A benchmark is not a new kind of dataset here. It is converted ONCE into
the same JSONL that `PublicQA` already reads, so the sweep, the control
and the figures run on it unchanged. The functions in this file are pure
(dict in, dict out) and are tested on CPU; the downloading lives in
scripts/fetch_tempcompass.py.

TempCompass (arXiv 2403.00476), as published on the Hugging Face hub:

    one row = {video_id, question, answer, dim}
    multi-choice   question "What is ... A. x B. y C. z"   answer "A. x"
    yes_no         question "Is the man dunking?"          answer "yes"
    dim            action | direction | speed | order | attribute_change
    video file     <video_id>.mp4

`dim` becomes the row's `category`, which is the breakdown this study
reports. Every TempCompass question is filed under QType.TEMPORAL because
the benchmark is built to test temporal perception.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

TEMPCOMPASS_DIMS = ("action", "direction", "speed", "order", "attribute_change")
TEMPCOMPASS_TASKS = ("multi-choice", "yes_no")

# The instruction appended to a multiple-choice question. It asks for the
# letter only, so the answer is one or two tokens and the grader has
# something unambiguous to read. This is a CHOICE of this study: the MARC
# paper answers with a chain-of-thought prompt instead (see SPEC-006, Open).
MC_POST_PROMPT = "\nPlease directly give the best option:"
YESNO_POST_PROMPT = "\nPlease answer yes or no:"

VIDEO_SUFFIXES = (".mp4", ".webm", ".mkv", ".avi", ".mov")

# "A. text" where the letter starts the string or follows whitespace. The
# option text runs up to the next lettered option or the end.
_OPTION = re.compile(
    r"(?:(?<=\s)|^)([A-H])[.)]\s+(.*?)(?=\s+[A-H][.)]\s|\s*$)", re.S
)


def parse_options(question: str) -> dict[str, str]:
    """Lettered options found in a question, e.g. {"A": "left to right"}.

    Works whether the options sit on their own lines or inline after the
    question. Only a run that starts at A and continues in order counts,
    so a stray "B." inside ordinary text is not taken for an option.
    """
    found: dict[str, str] = {}
    expected = "A"
    for letter, text in _OPTION.findall(question):
        if letter != expected:
            continue
        found[letter] = " ".join(text.split())
        expected = chr(ord(expected) + 1)
    return found if len(found) >= 2 else {}


def tempcompass_record(
    row: dict,
    task: str = "multi-choice",
    post_prompt: str | None = None,
) -> dict:
    """One TempCompass row -> one line of this repo's JSONL manifest.

    The question written to the manifest is exactly what the model is
    asked, instruction included, so the manifest is a full record of the
    prompt.
    """
    if task not in TEMPCOMPASS_TASKS:
        raise ValueError(f"unknown task {task!r}; have {TEMPCOMPASS_TASKS}")
    for key in ("video_id", "question", "answer", "dim"):
        if key not in row:
            raise ValueError(f"row is missing {key!r}: {row}")

    video_id = str(row["video_id"])
    question = str(row["question"]).strip()
    answer = str(row["answer"]).strip()
    dim = str(row["dim"]).strip()

    meta: dict = {"category": dim, "benchmark": "tempcompass", "task": task}
    if task == "multi-choice":
        options = parse_options(question)
        if not options:
            raise ValueError(f"no lettered options found in: {question!r}")
        letter = answer[:1].upper()
        if letter not in options:
            raise ValueError(f"answer {answer!r} is not one of {sorted(options)}")
        meta.update(grader="mc", options=options)
        answer = letter
        suffix = MC_POST_PROMPT if post_prompt is None else post_prompt
    else:
        if answer.lower() not in ("yes", "no"):
            raise ValueError(f"yes_no answer is {answer!r}")
        meta.update(grader="yesno")
        answer = answer.lower()
        suffix = YESNO_POST_PROMPT if post_prompt is None else post_prompt

    return {
        "sample_id": f"tc-{task}-{video_id}-{_slug(question)}",
        "video_path": f"{video_id}.mp4",
        "question": question + suffix,
        "answer": answer,
        "qtype": "temporal",
        "meta": meta,
    }


def unique_ids(records: list[dict]) -> list[dict]:
    """Make sample ids unique by numbering repeats. Order is preserved."""
    seen: dict[str, int] = {}
    out = []
    for rec in records:
        base = rec["sample_id"]
        n = seen.get(base, 0)
        seen[base] = n + 1
        out.append(rec if n == 0 else {**rec, "sample_id": f"{base}-{n}"})
    return out


def stratified(records: list[dict], per_category: int, seed: int = 0) -> list[dict]:
    """The same number of questions from every category, chosen reproducibly.

    A quick first pass should not be dominated by whichever category
    happens to come first in the file. Original order is kept.
    """
    if per_category < 1:
        raise ValueError(f"per_category must be >= 1, got {per_category}")
    by_cat: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        by_cat.setdefault(rec["meta"].get("category", ""), []).append(i)
    rng = random.Random(seed)
    keep: set[int] = set()
    for cat in sorted(by_cat):
        idx = by_cat[cat]
        keep.update(idx if len(idx) <= per_category else rng.sample(idx, per_category))
    return [rec for i, rec in enumerate(records) if i in keep]


def index_videos(root: str | Path) -> dict[str, str]:
    """Map video id (file stem) -> path relative to root, searching subfolders.

    The layout inside a benchmark's zip is not something to assume, so the
    files are found rather than guessed at.
    """
    root = Path(root)
    found: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            found.setdefault(path.stem, str(path.relative_to(root)))
    return found


def attach_videos(records: list[dict], videos: dict[str, str]) -> tuple[list[dict], list[str]]:
    """Point each record at its real file. Returns (usable, missing ids)."""
    usable, missing = [], []
    for rec in records:
        stem = Path(rec["video_path"]).stem
        if stem in videos:
            usable.append({**rec, "video_path": videos[stem]})
        else:
            missing.append(stem)
    return usable, sorted(set(missing))


def category_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in records:
        cat = rec["meta"].get("category", "")
        counts[cat] = counts.get(cat, 0) + 1
    return dict(sorted(counts.items()))


def _slug(text: str, n: int = 6) -> str:
    """Short stable tag so two questions on one video get different ids."""
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()[:n]
