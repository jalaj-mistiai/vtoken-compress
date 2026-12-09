#!/usr/bin/env python3
"""Re-run a benchmark with the MARC paper's own prompt. Safe to leave overnight.

    python scripts/run_paper_prompt.py \
        --data ~/data/tempcompass/tempcompass_mc.jsonl \
        --video-root ~/data/tempcompass/videos \
        --out results/tempcompass_paper_prompt.jsonl

    # print the tables again later, no GPU needed
    python scripts/run_paper_prompt.py --summarize --out results/tempcompass_paper_prompt.jsonl

The question this answers: the paper reports 38.05 on TempCompass for the
uncompressed base model, while this repo measures 62.4 with a prompt that
asks for the letter directly. Is the gap the prompt?

The prompt below is copied from Appendix A.1 of the paper (arXiv
2510.07915v3), which says it is adopted from Video-R1 and used "for both
evaluation and training", with at most 1,024 output tokens and decoding
that approximates greedy. Two things the paper does NOT state, so this
script has to assume them and says so in its output:
    * how the options are laid out inside {Question}
      (here: the benchmark's own text, one lettered option per line)
    * how the answer is read from the output and scored
      (here: three scorers are reported side by side)

Per question it runs two conditions:
    uncompressed   the model's own untouched generate()
    one_slice      this repo's pipeline, all slices merged into one

Every answer is appended to the output file as soon as it is produced, with
its FULL text, and a restart skips what is already there. The uncompressed
condition is finished for every question before one_slice starts, and the
questions are taken in a fixed shuffled order, so a run that stops early
leaves a random sample and not just the first videos in the file.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtoken.benchmarks import MC_POST_PROMPT  # noqa: E402
from vtoken.grade import extract_choice  # noqa: E402

# Appendix A.1 of the paper, verbatim.
QUESTION_TEMPLATE = (
    "{Question}\n"
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', "
    "'Hmm', 'oh, I see', 'let's break it down', etc., or other natural language "
    "thought expressions. It's encouraged to include self-reflection or verification "
    "in the reasoning process. Provide your detailed reasoning between the <think> "
    "and </think> tags, and then give your final answer between the <answer> and "
    "</answer> tags."
)
MULTIPLE_CHOICE = (" Please provide only the single option letter (e.g., A, B, C, D, etc.) "
                   "within the <answer> </answer> tags.")

ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
CONDITIONS = ("uncompressed", "one_slice")


def paper_prompt(question: str) -> str:
    raw = question[: -len(MC_POST_PROMPT)] if question.endswith(MC_POST_PROMPT) else question
    return QUESTION_TEMPLATE.format(Question=raw) + MULTIPLE_CHOICE


def score(text: str, answer: str, options: dict) -> dict:
    """Three ways of reading the same output, strictest first."""
    letter = answer.strip()[:1].upper()
    m = ANSWER_TAG.search(text)
    inside = m.group(1).strip() if m else None
    return {
        "has_answer_tag": inside is not None,
        "has_think_tag": "<think>" in text.lower(),
        # 1. only the letter, exactly, inside the tags
        "strict": inside is not None and inside == letter,
        # 2. inside the tags, but "B." or "B. right to left" also count
        "tag_lenient": inside is not None and extract_choice(inside, options) == letter,
        # 3. this repo's grader on the whole output: tags if present, otherwise its usual rules
        "lenient": extract_choice(text, options) == letter,
    }


def load_done(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.open():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut off by a crash; it will be redone
    return rows


def summarize(rows: list[dict], max_new: int | None = None) -> None:
    if not rows:
        print("nothing to summarise yet")
        return
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    pc = lambda rs, k: 100 * sum(bool(r[k]) for r in rs) / len(rs)  # noqa: E731

    print("\naccuracy %, by how the answer is read")
    print(f"{'condition':<14}{'n':>6}{'strict':>9}{'in tags':>9}{'lenient':>9}"
          f"{'has <answer>':>14}{'hit limit':>11}{'mean tokens':>13}")
    for cond in CONDITIONS:
        rs = by.get(cond, [])
        if not rs:
            continue
        limit = max_new or max(r["n_new_tokens"] for r in rs)
        hit = 100 * sum(r["n_new_tokens"] >= limit for r in rs) / len(rs)
        mean = sum(r["n_new_tokens"] for r in rs) / len(rs)
        print(f"{cond:<14}{len(rs):>6}{pc(rs, 'strict'):>9.1f}{pc(rs, 'tag_lenient'):>9.1f}"
              f"{pc(rs, 'lenient'):>9.1f}{pc(rs, 'has_answer_tag'):>14.1f}{hit:>11.1f}{mean:>13.0f}")

    cats = sorted({r["category"] for r in rows})
    for key, label in (("strict", "strict"), ("lenient", "lenient")):
        print(f"\nby category, {label} scoring")
        print(f"{'condition':<14}" + "".join(f"{c:>18}" for c in cats))
        for cond in CONDITIONS:
            rs = by.get(cond, [])
            if rs:
                print(f"{cond:<14}" + "".join(
                    f"{pc([r for r in rs if r['category'] == c] or [{key: 0}], key):>18.1f}" for c in cats))

    print("\nfor reference: the paper reports 38.05 (base model, 64 frames) and 55.34 (MARC, trained)")
    print("on TempCompass; this repo's direct-answer prompt gives 62.4 uncompressed, 52.7 at one")
    print("slice, and 40.4 with no video. The paper does not say how it scores, so compare its")
    print("numbers with all three columns, not one.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="the jsonl manifest")
    ap.add_argument("--video-root", default=None)
    ap.add_argument("--out", default="results/paper_prompt.jsonl")
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many questions")
    ap.add_argument("--seed", type=int, default=0, help="fixes the question order")
    ap.add_argument("--model", choices=["qwen", "stub"], default="qwen")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="applies to BOTH conditions; 1.05 is this model's shipped value")
    ap.add_argument("--summarize", action="store_true", help="print the tables from --out and exit")
    args = ap.parse_args()

    out_path = Path(args.out).expanduser()
    done_rows = load_done(out_path)
    if args.summarize:
        summarize(done_rows)
        return 0
    if not args.data:
        ap.error("--data is required unless --summarize is given")

    from vtoken.data import PublicQA

    samples = list(PublicQA(Path(args.data).expanduser(), video_root=args.video_root))
    random.Random(args.seed).shuffle(samples)
    if args.limit:
        samples = samples[: args.limit]
    done = {(r["sample_id"], r["condition"]) for r in done_rows}
    # the first condition is finished for every question before the second starts
    todo = [(s, c) for c in args.conditions for s in samples if (s.sample_id, c) not in done]
    print(f"{len(samples)} questions x {len(args.conditions)} conditions; "
          f"{len(done)} answers already saved, {len(todo)} to go")
    print("assumed, because the paper does not say: options as lettered lines; three scorers reported\n")
    if not todo:
        summarize(done_rows, args.max_new_tokens)
        return 0

    if args.model == "stub":
        print("!! STUB: canned answers, wiring check only\n")
        canned = ["<think>Let me think. It moves.</think><answer>{L}</answer>",
                  "<think>Hmm.</think><answer>{L}. the option text</answer>",
                  "The answer is {L}.", "Let me think about this carefully and never stop"]

        def generate(sample, cond):
            k = (hash((sample.sample_id, cond)) // 7) % len(canned)
            letter = sample.answer if k != 3 and hash(sample.sample_id) % 3 else "A"
            return canned[k].format(L=letter), 20 if k != 3 else args.max_new_tokens, 0.0, 0.0, 0
    else:
        from vtoken.compress import CosineMerge, compress
        from vtoken.model import QwenVLM
        from vtoken.position import Compact

        vlm = QwenVLM(model_id=args.model_id, max_new_tokens=args.max_new_tokens,
                      repetition_penalty=args.repetition_penalty)

        def generate(sample, cond):
            if cond == "uncompressed":
                g = vlm.answer_stock(sample)
            else:
                tokens = vlm.encode_video(sample)
                g = vlm.answer(sample, compress(tokens, CosineMerge(), 1, Compact()))
            return g.text, g.n_new_tokens, g.prefill_ms, g.decode_ms, g.n_visual_tokens

    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with out_path.open("a") as fh:
        for i, (s, cond) in enumerate(todo, start=1):
            asked = dataclasses.replace(s, question=paper_prompt(s.question))
            text, n_new, pre_ms, dec_ms, n_vis = generate(asked, cond)
            row = {
                "sample_id": s.sample_id, "condition": cond,
                "category": s.meta.get("category", s.qtype.value), "answer": s.answer,
                "n_new_tokens": n_new, "n_visual_tokens": n_vis,
                "prefill_ms": round(pre_ms, 1), "decode_ms": round(dec_ms, 1),
                **score(text, s.answer, s.meta.get("options") or {}),
                "text": text,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            done_rows.append(row)
            if i % 20 == 0 or i == len(todo):
                rate = (time.time() - started) / i
                left = rate * (len(todo) - i) / 3600
                print(f"  {i}/{len(todo)}   {rate:.1f} s per answer   about {left:.1f} h left", flush=True)
            if i == 4:
                print("\nfirst uncompressed answer, to see what the model does with this prompt:")
                first = next(r for r in done_rows if r["condition"] == args.conditions[0])
                print("  " + first["text"][:600].replace("\n", "\n  ") + "\n", flush=True)

    summarize(done_rows, args.max_new_tokens)
    print(f"\nall answers, with full text, are in {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
