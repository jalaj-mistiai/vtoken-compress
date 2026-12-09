#!/usr/bin/env python3
"""Read a finished sweep and print the numbers a write-up needs. No GPU.

    python scripts/analyze_results.py \
        --csv results/tempcompass_full_fps1.csv \
        --manifest ~/data/tempcompass/tempcompass_mc.jsonl

Six short tables:
    A  accuracy per category: guessing level, uncompressed, most compressed,
       and the drop, each with a 95% interval
    B  merging against dropping frames, question by question
    C  the three timestamp rules for a merged slice
    D  how many answers the grader could not read
    E  how many slices the clips really have, and the ratio really reached
    F  time and memory

Intervals are bootstrap intervals over QUESTIONS: the questions are
resampled with replacement 2,000 times and the middle 95% is reported.
Differences are paired, i.e. computed on the same questions, which is why
they can be tighter than the two separate intervals suggest.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtoken.grade import extract_choice  # noqa: E402

BOOT = 2000


def ci(values: np.ndarray, rs: np.random.RandomState) -> tuple[float, float, float]:
    """mean and 95% bootstrap interval of per-question values."""
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rs.randint(0, n, size=(BOOT, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def pct(m: float, lo: float, hi: float, signed: bool = False) -> str:
    f = "{:+.1f}" if signed else "{:.1f}"
    return f"{f.format(100 * m)} [{f.format(100 * lo)}, {f.format(100 * hi)}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--manifest", default=None,
                    help="the jsonl the sweep ran on; needed for tables A (guessing level) and D")
    ap.add_argument("--merge", default="cosine_merge")
    ap.add_argument("--drop", default="uniform_drop")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(Path(args.csv).expanduser())))
    if not rows:
        print("empty csv")
        return 1
    stub = any(r["compressor"].startswith("stub:") for r in rows)
    for r in rows:
        r["compressor"] = r["compressor"].replace("stub:", "")
        r["ok"] = r["correct"].lower() == "true"
        r["target_ratio"] = int(r["target_ratio"])
    if stub:
        print("!! stub rows: these are not measurements\n")

    options = {}
    if args.manifest:
        for line in open(Path(args.manifest).expanduser()):
            rec = json.loads(line)
            options[rec["sample_id"]] = rec.get("meta", {}).get("options") or {}

    ids = sorted({r["sample_id"] for r in rows})
    pos = {s: i for i, s in enumerate(ids)}
    n = len(ids)
    cat_of = {}
    for r in rows:
        cat_of[r["sample_id"]] = r.get("category") or r["qtype"]
    cats = sorted(set(cat_of.values()))
    cat_arr = np.array([cat_of[s] for s in ids])
    ratios = sorted({r["target_ratio"] for r in rows if r["target_ratio"] > 1})
    top = max(ratios)
    policies = sorted({r["policy"] for r in rows if r["compressor"] == args.merge})
    rs = np.random.RandomState(0)

    def vec(compressor: str, ratio: int, policy: str | None = None) -> np.ndarray:
        """Per-question accuracy (0..1); averaged over policies when policy is None."""
        tot, cnt = np.zeros(n), np.zeros(n)
        for r in rows:
            if r["compressor"] != compressor or r["target_ratio"] != ratio:
                continue
            if policy is not None and r["policy"] != policy:
                continue
            tot[pos[r["sample_id"]]] += r["ok"]
            cnt[pos[r["sample_id"]]] += 1
        if (cnt == 0).any():
            return np.full(n, np.nan)
        return tot / cnt

    base = vec("identity", 1)
    print(f"{n} questions, compressors: {args.merge} / {args.drop}, "
          f"timestamp rules: {', '.join(policies)}\n")

    # ---- A ---------------------------------------------------------------
    squeezed = vec(args.merge, top)
    print(f"A. accuracy by category, % with 95% interval   ({args.merge}, averaged over timestamp rules)")
    print(f"   {'category':<18}{'n':>5}{'guess':>7}  {'uncompressed':<24}{'at ' + str(top) + 'x':<24}{'change':<24}")
    for name in cats + ["ALL"]:
        m = np.ones(n, bool) if name == "ALL" else cat_arr == name
        guess = ""
        if options:
            g = [1 / len(options[s]) for s in np.array(ids)[m] if options.get(s)]
            guess = f"{100 * np.mean(g):.0f}" if g else ""
        print(f"   {name:<18}{int(m.sum()):>5}{guess:>7}  {pct(*ci(base[m], rs)):<24}"
              f"{pct(*ci(squeezed[m], rs)):<24}{pct(*ci((squeezed - base)[m], rs), signed=True):<24}")
    print("   'guess' is the score of picking an option at random. A category whose\n"
          "   uncompressed score sits near it has nothing to lose.\n")

    # ---- B ---------------------------------------------------------------
    print(f"B. {args.merge} minus {args.drop}, points, paired by question (positive = merging is better)")
    print(f"   {'ratio':<8}{'all questions':<24}" + "".join(f"{c:<24}" for c in cats))
    for ratio in ratios:
        d = vec(args.merge, ratio) - vec(args.drop, ratio)
        line = f"   {str(ratio) + 'x':<8}{pct(*ci(d, rs), signed=True):<24}"
        line += "".join(f"{pct(*ci(d[cat_arr == c], rs), signed=True):<24}" for c in cats)
        print(line)
    print("   An interval that contains 0 means no detectable difference.\n")

    # ---- C ---------------------------------------------------------------
    if len(policies) > 1:
        print(f"C. timestamp rule for a merged slice, accuracy %   ({args.merge})")
        print(f"   {'ratio':<8}" + "".join(f"{p:<16}" for p in policies)
              + "   best minus worst, paired")
        for ratio in ratios:
            vs = {p: vec(args.merge, ratio, p) for p in policies}
            means = {p: v.mean() for p, v in vs.items()}
            hi_p, lo_p = max(means, key=means.get), min(means, key=means.get)
            print(f"   {str(ratio) + 'x':<8}" + "".join(f"{100 * means[p]:<16.1f}" for p in policies)
                  + f"   {pct(*ci(vs[hi_p] - vs[lo_p], rs), signed=True)}")
        print()

    # ---- D ---------------------------------------------------------------
    if options:
        print("D. answers the grader could not read (counted as wrong), %")
        for label, comp, ratio in (("stock", "stock", 1), ("uncompressed", "identity", 1),
                                   (f"{args.merge} {top}x", args.merge, top)):
            sel = [r for r in rows if r["compressor"] == comp and r["target_ratio"] == ratio]
            if not sel:
                continue
            bad = sum(extract_choice(r["predicted"], options.get(r["sample_id"], {})) is None
                      for r in sel)
            print(f"   {label:<22}{100 * bad / len(sel):5.2f}   ({bad} of {len(sel)})")
        print()

    # ---- E ---------------------------------------------------------------
    ident = [r for r in rows if r["compressor"] == "identity"]
    slices = np.array([int(r["n_slices_in"]) for r in ident])
    toks = np.array([int(r["n_tokens_in"]) for r in ident])
    print("E. how long the clips really are")
    print(f"   slices per clip : min {slices.min()}, median {int(np.median(slices))}, "
          f"mean {slices.mean():.1f}, max {slices.max()}")
    print(f"   visual tokens   : mean {toks.mean():.1f}, max {toks.max()}")
    common = Counter(slices.tolist()).most_common(6)
    print("   most common     : " + ", ".join(f"{k} slices x{v}" for k, v in common))
    print(f"   {'asked':<8}{'mean ratio reached':<22}{'mean tokens left':<18}")
    for ratio in ratios:
        sel = [r for r in rows if r["compressor"] == args.merge and r["target_ratio"] == ratio]
        reached = np.mean([int(r["n_tokens_in"]) / max(int(r["n_tokens_out"]), 1) for r in sel])
        left = np.mean([int(r["n_tokens_out"]) for r in sel])
        print(f"   {str(ratio) + 'x':<8}{reached:<22.2f}{left:<18.1f}")
    print()

    # ---- F ---------------------------------------------------------------
    print("F. time per answer (ms, mean) and peak GPU memory (GB, max)")
    print(f"   {'':<26}{'prefill':>9}{'decode':>9}{'new tokens':>12}{'peak GB':>9}")
    groups = [("stock (total in prefill)", "stock", 1), ("uncompressed", "identity", 1)]
    groups += [(f"{args.merge} {r}x", args.merge, r) for r in ratios]
    for label, comp, ratio in groups:
        sel = [r for r in rows if r["compressor"] == comp and r["target_ratio"] == ratio]
        if not sel:
            continue
        pre = np.mean([float(r["prefill_ms"]) for r in sel])
        dec = np.mean([float(r["decode_ms"]) for r in sel])
        new = np.mean([float(r["n_new_tokens"]) for r in sel])
        peak = max(float(r["peak_vram_mb"]) for r in sel) / 1024
        print(f"   {label:<26}{pre:>9.0f}{dec:>9.0f}{new:>12.1f}{peak:>9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
