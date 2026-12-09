#!/usr/bin/env python3
"""Turn results.csv into the figures the post needs.

    python scripts/make_figures.py --csv results/public.csv --out results/figures

Figure 1 is the headline: accuracy vs compression ratio, one line per
question type. If the temporal line falls away from the object line, that
is the finding. If all four fall together, that is also the finding: it
would mean the damage is information loss rather than timeline collapse.
Either way the figure gets published.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

QTYPES = ["object", "count", "spatial", "temporal"]
# colour-blind safe, and distinct markers in case the post is read in grey
COLORS = {"object": "#0173B2", "count": "#DE8F05",
          "spatial": "#029E73", "temporal": "#CC3311"}
MARKERS = {"object": "o", "count": "s", "spatial": "^", "temporal": "D"}
STYLES = ["-", "--", ":", "-."]
# for a benchmark's own sub-types, which are not known in advance
PALETTE = ["#0173B2", "#DE8F05", "#029E73", "#CC3311", "#7B4EA3", "#56B4E9", "#949494"]
SHAPES = ["o", "s", "^", "D", "v", "P", "X"]


def groups_of(rows: list[dict]) -> tuple[str, list[str]]:
    """Which column splits the lines: a benchmark's categories if it has
    them, otherwise the four question types."""
    cats = sorted({r.get("category", "") for r in rows} - {""})
    if cats:
        return "category", cats
    return "qtype", [q for q in QTYPES if any(r["qtype"] == q for r in rows)]


def load(path: Path) -> list[dict]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path} is empty")
    if any(r["compressor"].startswith("stub:") for r in rows):
        print("!! these rows came from the stub model: figures show shape only\n")
    for r in rows:
        r["compressor"] = r["compressor"].replace("stub:", "")
        r["correct"] = r["correct"].lower() == "true"
        r["target_ratio"] = int(r["target_ratio"])
        r["prefill_ms"] = float(r["prefill_ms"])
        r["decode_ms"] = float(r["decode_ms"])
    return [r for r in rows if r["compressor"] != "stock"]


def series(rows: list[dict], compressor: str, policy: str | None = None) -> list[dict]:
    """Rows for one line: the compressor above 1x, identity at 1x."""
    out = [r for r in rows if r["compressor"] == "identity"]
    out += [
        r for r in rows
        if r["compressor"] == compressor and (policy is None or r["policy"] == policy)
    ]
    return out


def acc_by_ratio(rows: list[dict]) -> dict[int, float]:
    hits = defaultdict(lambda: [0, 0])
    for r in rows:
        hits[r["target_ratio"]][0] += r["correct"]
        hits[r["target_ratio"]][1] += 1
    return {k: h / n for k, (h, n) in sorted(hits.items()) if n}


def _axes(ax, title: str, ylabel: str = "accuracy") -> None:
    ax.set_xscale("log", base=2)
    ax.set_xlabel("compression ratio  (1x = uncompressed)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ticks = sorted({int(t) for line in ax.get_lines() for t in line.get_xdata()})
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t}x" for t in ticks])
        ax.minorticks_off()


def figure_1(rows, out: Path, compressor: str, policy: str | None) -> None:
    """Accuracy vs ratio, split by question type. The headline."""
    import matplotlib.pyplot as plt

    sel = series(rows, compressor, policy)
    if not any(r["compressor"] == compressor for r in sel):
        print(f"skip figure 1: no rows for {compressor}")
        return
    col, groups = groups_of(sel)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, g in enumerate(groups):
        acc = acc_by_ratio([r for r in sel if r[col] == g])
        if acc:
            ax.plot(list(acc), list(acc.values()),
                    marker=MARKERS.get(g, SHAPES[i % len(SHAPES)]),
                    color=COLORS.get(g, PALETTE[i % len(PALETTE)]),
                    label=g, linewidth=2, markersize=6)
    what = "question type" if col == "qtype" else "category"
    _axes(ax, f"What compression costs, by {what}")
    ax.legend(frameon=False)
    fig.tight_layout()
    name = f"fig1_accuracy_by_{col}.png"
    fig.savefig(out / name, dpi=200)
    plt.close(fig)
    print(f"wrote {out / name}")


def figure_2(rows, out: Path) -> None:
    """Merging vs just dropping frames. Does the method earn its place?"""
    import matplotlib.pyplot as plt

    names = sorted({r["compressor"] for r in rows} - {"identity"})
    if len(names) < 2:
        print("skip figure 2: need two compressors")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, style in zip(names, STYLES):
        acc = acc_by_ratio(series(rows, name))
        ax.plot(list(acc), list(acc.values()), style, marker="o", linewidth=2, label=name)
    _axes(ax, "Does merging frames beat simply dropping them?",
          "accuracy, all question types")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig2_merge_vs_drop.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out / 'fig2_merge_vs_drop.png'}")


def figure_3(rows, out: Path, compressor: str) -> None:
    """Where the time goes: prefill and decode per ratio."""
    import matplotlib.pyplot as plt

    sel = [r for r in series(rows, compressor) if r["prefill_ms"] > 0]
    if not sel:
        print("skip figure 3: no timing recorded")
        return
    pre, dec = defaultdict(list), defaultdict(list)
    for r in sel:
        pre[r["target_ratio"]].append(r["prefill_ms"])
        dec[r["target_ratio"]].append(r["decode_ms"])
    xs = sorted(pre)
    mean = lambda v: sum(v) / len(v)  # noqa: E731

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, [mean(pre[x]) for x in xs], marker="o", linewidth=2,
            color="#0173B2", label="prefill")
    ax.plot(xs, [mean(dec[x]) for x in xs], "--", marker="s", linewidth=2,
            color="#DE8F05", label="decode")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x}x" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel("compression ratio")
    ax.set_ylabel("mean time per answer (ms)")
    ax.set_ylim(bottom=0)
    ax.set_title("Compression buys prefill time, not decode time")
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_prefill_vs_decode.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out / 'fig3_prefill_vs_decode.png'}")


def figure_4(rows, out: Path, compressor: str) -> None:
    """Does the unspecified position choice change temporal accuracy?"""
    import matplotlib.pyplot as plt

    policies = sorted({r["policy"] for r in rows if r["compressor"] == compressor})
    if len(policies) < 2:
        print("skip figure 4: need two position policies (run with --policies)")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for pol, style in zip(policies, STYLES):
        sel = [r for r in series(rows, compressor, pol) if r["qtype"] == "temporal"]
        acc = acc_by_ratio(sel)
        if acc:
            ax.plot(list(acc), list(acc.values()), style, marker="D",
                    linewidth=2, label=pol)
    _axes(ax, "Temporal questions under each position policy",
          "accuracy, temporal questions")
    ax.legend(frameon=False, title="timestamp given to a merged slice")
    fig.tight_layout()
    fig.savefig(out / "fig4_position_policy.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out / 'fig4_position_policy.png'}")


def table_markdown(rows, out: Path, compressor: str) -> None:
    """The numbers, as a markdown table to paste into the post."""
    sel = series(rows, compressor)
    col, groups = groups_of(sel)
    lines = ["| ratio | n | overall | " + " | ".join(groups) + " |",
             "| ---: | ---: | ---: | " + " | ".join(["---:"] * len(groups)) + " |"]
    for ratio in sorted({r["target_ratio"] for r in sel}):
        sub = [r for r in sel if r["target_ratio"] == ratio]
        cells = []
        for q in groups:
            qs = [r for r in sub if r[col] == q]
            cells.append(f"{sum(r['correct'] for r in qs) / len(qs):.3f}" if qs else "-")
        overall = sum(r["correct"] for r in sub) / len(sub)
        lines.append(f"| {ratio}x | {len(sub)} | {overall:.3f} | " + " | ".join(cells) + " |")
    path = out / "table.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}\n")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/results.csv")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--compressor", default="cosine_merge")
    ap.add_argument("--policy", default=None,
                    help="restrict figure 1 to one position policy")
    args = ap.parse_args()

    rows = load(Path(args.csv))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:
        print("matplotlib not installed: writing the table only")
        table_markdown(rows, out, args.compressor)
        return 0

    figure_1(rows, out, args.compressor, args.policy)
    figure_2(rows, out)
    figure_3(rows, out, args.compressor)
    figure_4(rows, out, args.compressor)
    table_markdown(rows, out, args.compressor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
