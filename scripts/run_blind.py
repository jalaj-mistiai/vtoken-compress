#!/usr/bin/env python3
"""Blind baseline: the same questions, the same model, NO video.

    python scripts/run_blind.py \
        --data ~/data/tempcompass/tempcompass_mc.jsonl \
        --sweep results/tempcompass_full_fps1.csv \
        --out results/tempcompass_blind.csv

Whatever the model scores here it gets from the question text alone: its
habits, its guesses, and any hint in the wording. That is the real floor
for each category, and it is usually higher than picking at random.

Why it matters: when compression "costs nothing" on a category, there are
two very different explanations. Either the model is robust there, or it
was never using the video for that category in the first place. Only this
run can tell them apart.

The question text is unchanged, so it still says "in the video". If the
model refuses to answer without one, that shows up in the "unreadable"
column, and the blind score is then a lower bound on the floor.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtoken.data import PublicQA  # noqa: E402
from vtoken.grade import extract_choice, grader_for  # noqa: E402

BOOT = 2000


def ci(values, rs) -> str:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return "-"
    means = v[rs.randint(0, len(v), size=(BOOT, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"{100 * v.mean():.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the jsonl manifest the sweep ran on")
    ap.add_argument("--sweep", default=None,
                    help="a finished sweep csv, to print its numbers beside the blind ones")
    ap.add_argument("--out", default="results/blind.csv")
    ap.add_argument("--model", choices=["qwen", "stub"], default="qwen")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--merge", default="cosine_merge")
    args = ap.parse_args()

    samples = list(PublicQA(Path(args.data).expanduser(), limit=args.limit))
    print(f"{len(samples)} questions, no video")

    if args.model == "stub":
        print("!! STUB: always answers 'A'. Wiring check only.\n")

        def ask(question: str) -> str:
            return "A"
    else:
        import torch

        from vtoken.model import QwenVLM

        vlm = QwenVLM(model_id=args.model_id, max_new_tokens=args.max_new_tokens)

        def ask(question: str) -> str:
            messages = [{"role": "user", "content": [{"type": "text", "text": question}]}]
            text = vlm.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = vlm.processor(text=[text], padding=True, return_tensors="pt").to(vlm.model.device)
            with torch.no_grad():
                out = vlm.model.generate(      # same decoding rule as the sweep's stock row
                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                    repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                )
            new = out[0, inputs["input_ids"].shape[1]:]
            return vlm.processor.tokenizer.decode(new, skip_special_tokens=True).strip()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(samples, start=1):
        pred = ask(s.question)
        options = s.meta.get("options") or {}
        rows.append({
            "sample_id": s.sample_id,
            "category": s.meta.get("category", s.qtype.value),
            "answer": s.answer,
            "choice": extract_choice(pred, options) or "",
            "correct": grader_for(s).grade(s, pred),
            "n_options": len(options),
            "predicted": pred[:200],
        })
        if i % 100 == 0 or i == len(samples):
            print(f"  {i}/{len(samples)}")
            with out_path.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    # numbers from the finished sweep, for the side-by-side
    seen, squeezed = {}, defaultdict(list)
    if args.sweep:
        sweep = list(csv.DictReader(open(Path(args.sweep).expanduser())))
        top = max(int(r["target_ratio"]) for r in sweep)
        for r in sweep:
            ok = r["correct"].lower() == "true"
            comp = r["compressor"].replace("stub:", "")
            if comp == "identity":
                seen[r["sample_id"]] = ok
            elif comp == args.merge and int(r["target_ratio"]) == top:
                squeezed[r["sample_id"]].append(ok)

    rs = np.random.RandomState(0)
    cats = sorted({r["category"] for r in rows})
    print("\naccuracy %, with 95% interval")
    head = f"{'category':<18}{'n':>5}{'random':>8}  {'blind (no video)':<22}"
    if seen:
        head += f"{'uncompressed':<22}{'one slice':<22}"
    head += f"{'unreadable %':>13}   answers chosen"
    print(head)
    for name in cats + ["ALL"]:
        sel = [r for r in rows if name == "ALL" or r["category"] == name]
        rand = np.mean([1 / r["n_options"] for r in sel if r["n_options"]]) if any(
            r["n_options"] for r in sel) else float("nan")
        line = f"{name:<18}{len(sel):>5}{100 * rand:>8.0f}  {ci([r['correct'] for r in sel], rs):<22}"
        if seen:
            ids = [r["sample_id"] for r in sel]
            line += f"{ci([seen[i] for i in ids if i in seen], rs):<22}"
            line += f"{ci([np.mean(squeezed[i]) for i in ids if squeezed.get(i)], rs):<22}"
        unread = 100 * sum(not r["choice"] for r in sel) / len(sel)
        picks = Counter(r["choice"] or "?" for r in sel)
        line += f"{unread:>13.1f}   " + " ".join(f"{k}:{v}" for k, v in sorted(picks.items()))
        print(line)

    print("\nfirst three answers, to see how the model responds with no video:")
    for r in rows[:3]:
        print(f"  {r['predicted'][:90]!r}")
    print(f"\nwrote {len(rows)} rows to {out_path}")
    print("\nReading it: where 'blind' is close to 'one slice', the compressed model is doing")
    print("no better than a model that never saw the video. Where 'blind' is close to")
    print("'uncompressed', the video was not helping on that category to begin with.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
