#!/usr/bin/env python3
"""Turn existing CV pipeline output into QA pairs.

The bottleneck in this whole study is questions with checkable answers. If
you already run detectors, trackers and zone logic over this footage, you
already have verified answers -- they just are not phrased as questions yet.

    python scripts/make_qa_from_pipeline.py \
        --events /secure/exports/events.jsonl \
        --out /secure/qa/internal.jsonl

Input: one JSON object per detected event.

    {"clip_id": "cam2_1432", "video_path": "/secure/clips/cam2_1432.mp4",
     "t": 14.2, "label": "person", "attrs": {"hard_hat": false},
     "track_id": 7, "zone": "loading_bay"}

Output: the `Sample` jsonl the sweep reads.

TWO CAUTIONS, both of which will bite:

1. Your pipeline is ground truth only where it is actually reliable. Sample
   and hand-check every category before trusting it, and drop any category
   the pipeline itself gets wrong often. A noisy label does not produce a
   noisy measurement -- it produces a confident wrong one.

2. Output goes OUTSIDE the repo. InternalQA refuses a manifest inside the
   tree, and this script refuses to write one there.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_events(path: Path) -> dict[str, list[dict]]:
    by_clip: dict[str, list[dict]] = defaultdict(list)
    with path.open() as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: {exc}")
            if "clip_id" not in ev:
                raise SystemExit(f"{path}:{lineno}: missing clip_id")
            by_clip[ev["clip_id"]].append(ev)
    for evs in by_clip.values():
        evs.sort(key=lambda e: e.get("t", 0.0))
    return by_clip


# --------------------------------------------------------------------------
# generators -- one per question type
# --------------------------------------------------------------------------


def gen_object(clip: str, evs: list[dict], min_gap: float = 0.0) -> list[dict]:
    """Attribute presence. "is anyone without a hard hat?" """
    out = []
    attrs = defaultdict(set)
    for e in evs:
        for k, v in (e.get("attrs") or {}).items():
            attrs[k].add(bool(v))
    for attr, values in attrs.items():
        pretty = attr.replace("_", " ")
        out.append(
            _q(clip, evs, f"is anyone without a {pretty}?",
               "yes" if False in values else "no", "object",
               {"rule": f"attrs.{attr} contains False"})
        )
    return out


def gen_count(clip: str, evs: list[dict], min_gap: float = 0.0) -> list[dict]:
    """Distinct tracks. "how many people appear?" """
    tracks = defaultdict(set)
    for e in evs:
        if e.get("track_id") is not None:
            tracks[e.get("label", "object")].add(e["track_id"])
    return [
        _q(clip, evs, f"how many distinct {label}s appear?", str(len(ids)),
           "count", {"rule": f"unique track_id where label={label}"})
        for label, ids in tracks.items()
    ]


def gen_spatial(clip: str, evs: list[dict], min_gap: float = 0.0) -> list[dict]:
    """Zone membership. "is the forklift in the loading bay?" """
    out = []
    seen = {(e.get("label"), e.get("zone")) for e in evs if e.get("zone")}
    zones = {z for _, z in seen}
    labels = {l for l, _ in seen}
    for label in labels:
        for zone in zones:
            out.append(
                _q(clip, evs,
                   f"is the {label} in the {zone.replace('_', ' ')}?",
                   "yes" if (label, zone) in seen else "no",
                   "spatial", {"rule": f"zone={zone} for label={label}"})
            )
    return out


def gen_temporal(clip: str, evs: list[dict], min_gap: float = 2.0) -> list[dict]:
    """Event ordering -- the questions compression is predicted to break.

    Only generated when the two first-appearances are at least `min_gap`
    apart. Two events 0.3s apart are not a temporal question, they are a
    coin flip dressed as one.
    """
    first: dict[str, float] = {}
    for e in evs:
        label = e.get("label")
        if label and label not in first:
            first[label] = float(e.get("t", 0.0))

    labels = sorted(first)
    out = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            gap = abs(first[a] - first[b])
            if gap < min_gap:
                continue
            out.append(
                _q(clip, evs, f"does the {a} appear before the {b}?",
                   "yes" if first[a] < first[b] else "no", "temporal",
                   {"rule": "first appearance order", "gap_s": round(gap, 2)})
            )
    return out


DEFAULT_MIN_GAP = 2.0

GENERATORS = {
    "object": gen_object,
    "count": gen_count,
    "spatial": gen_spatial,
    "temporal": gen_temporal,
}


def _q(clip: str, evs: list[dict], question: str, answer: str,
       qtype: str, meta: dict) -> dict:
    return {
        "sample_id": f"{clip}__{qtype}__{abs(hash(question)) % 10**6:06d}",
        "video_path": evs[0].get("video_path", f"{clip}.mp4"),
        "question": question,
        "answer": answer,
        "qtype": qtype,
        "meta": {"clip_id": clip, "derived": True, **meta},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--types", nargs="*", default=list(GENERATORS),
                    choices=list(GENERATORS))
    ap.add_argument("--max-per-clip", type=int, default=4)
    ap.add_argument("--min-gap", type=float, default=DEFAULT_MIN_GAP,
                    help="seconds between events for a temporal question")
    ap.add_argument("--allow-in-repo", action="store_true",
                    help="override the safety check. Do not use for customer data.")
    args = ap.parse_args()

    out_path = Path(args.out).resolve()
    if not args.allow_in_repo and _within(out_path, REPO_ROOT):
        print(f"refusing to write {out_path} inside the repo ({REPO_ROOT}).")
        print("Derived questions inherit the footage's restrictions. Write outside.")
        return 2

    by_clip = load_events(Path(args.events))
    print(f"{len(by_clip)} clips, "
          f"{sum(len(v) for v in by_clip.values())} events")

    samples: list[dict] = []
    for clip, evs in sorted(by_clip.items()):
        # Round-robin across types. Concatenating and truncating would starve
        # whichever generator runs last -- temporal, the one that matters.
        per_type = {t: GENERATORS[t](clip, evs, args.min_gap) for t in args.types}
        made: list[dict] = []
        while len(made) < args.max_per_clip and any(per_type.values()):
            for t in args.types:
                if per_type[t] and len(made) < args.max_per_clip:
                    made.append(per_type[t].pop(0))
        samples.extend(made)

    counts = defaultdict(int)
    for s in samples:
        counts[s["qtype"]] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(s) for s in samples) + "\n")

    print(f"\nwrote {len(samples)} samples to {out_path}")
    for t in GENERATORS:
        print(f"  {t:<10} {counts[t]:>5}")

    if "temporal" in args.types and counts["temporal"] == 0:
        print("\n!! NO TEMPORAL QUESTIONS GENERATED")
        print("   Temporal degradation is the study's headline -- without this")
        print("   column there is nothing to report. Usual causes:")
        print(f"     - events too close together for --min-gap {args.min_gap}s")
        print("     - every clip contains only one distinct label")
        print("   Check the gap distribution before lowering --min-gap: two events")
        print("   0.3s apart make a question the model cannot answer either.")

    thin = [t for t in args.types if 0 < counts[t] < 30]
    if thin:
        print(f"\nthin categories: {thin}")
        print("Under ~30 samples per type the per-type accuracy is noise.")
    print("\nBEFORE USING THESE: hand-check a sample of each category.")
    print("A wrong label produces a confident wrong finding, not a noisy one.")
    return 0


def _within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
