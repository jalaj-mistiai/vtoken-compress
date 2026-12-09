#!/usr/bin/env python3
"""Phase 0 gate: does our formula agree with the real Qwen processor?

Two independent checks, because they can fail differently:

  A. our smart_resize vs transformers' own smart_resize
     -- pins the resize arithmetic, no model download needed.

  B. our count_video_tokens vs what AutoProcessor actually emits for a
     synthetic clip -- pins the whole pipeline including the temporal patch.

Run:
    python scripts/verify_tokens.py            # check A only
    python scripts/verify_tokens.py --full     # both (downloads the processor)

A mismatch here is the most valuable output of the whole phase. Report the
number, do not patch the formula until you understand which rule differs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtoken.tokens import VideoConfig, count_video_tokens, smart_resize  # noqa: E402

CFG = VideoConfig()

CASES = [
    ("16:9 1080p", 1080, 1920),
    ("4:3", 1080, 1440),
    ("square", 1000, 1000),
    ("ultrawide", 1080, 2560),
    ("below min_pixels", 60, 80),
    ("odd dims", 721, 1281),
]


def check_resize() -> tuple[int, bool]:
    """A: our smart_resize vs the one shipped in transformers.

    Returns (failures, ran). A skipped check is NOT a pass.
    """
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            smart_resize as hf_smart_resize,
        )
    except ImportError:
        print("SKIP  check A: transformers not installed")
        print("      pip install 'transformers>=4.49'")
        return 0, False

    print(f"{'case':<20} {'ours':>12} {'transformers':>14}   verdict")
    print("-" * 62)
    failures = 0
    for label, h, w in CASES:
        ours = smart_resize(h, w, CFG)
        try:
            theirs = hf_smart_resize(
                h, w,
                factor=CFG.factor,
                min_pixels=CFG.min_pixels,
                max_pixels=CFG.max_pixels,
            )
        except Exception as exc:  # their guards may differ
            print(f"{label:<20} {str(ours):>12} {'error':>14}   {type(exc).__name__}: {exc}")
            failures += 1
            continue

        ok = tuple(ours) == tuple(theirs)
        failures += not ok
        print(
            f"{label:<20} {str(ours):>12} {str(tuple(theirs)):>14}   "
            f"{'ok' if ok else 'MISMATCH'}"
        )
    return failures, True


def check_processor(model_id: str) -> tuple[int, bool]:
    """B: our token count vs what the processor really emits.

    Returns (failures, ran).
    """
    try:
        import numpy as np
        import torch
        from transformers import AutoProcessor
    except ImportError as exc:
        print(f"SKIP  check B: {exc}")
        return 0, False

    print(f"\nloading {model_id} ...")
    # Load with OUR caps. The processor's own default is ~16,384 patches per
    # frame, 128x looser than MARC's setting -- comparing against the default
    # measures a different configuration, not the formula.
    proc = AutoProcessor.from_pretrained(
        model_id, min_pixels=CFG.min_pixels, max_pixels=CFG.max_pixels
    )
    # belt and braces: versions differ on whether the kwargs reach the video path
    proc.image_processor.min_pixels = CFG.min_pixels
    proc.image_processor.max_pixels = CFG.max_pixels
    print(f"processor caps: min_pixels={proc.image_processor.min_pixels} "
          f"max_pixels={proc.image_processor.max_pixels}")

    n_frames, h, w = 8, 1080, 1920
    video = torch.from_numpy(
        np.random.RandomState(0).randint(0, 255, (n_frames, 3, h, w), dtype=np.uint8)
    )

    out = proc.image_processor(images=None, videos=video, return_tensors="pt")
    grid = out["video_grid_thw"][0].tolist()  # (t, h, w) in 14px patches
    merge = getattr(proc.image_processor, "merge_size", 2)
    actual = int(grid[0] * grid[1] * grid[2] / (merge * merge))

    ours = count_video_tokens(n_frames, h, w, CFG)
    ok = ours == actual
    print(f"\n{'':<20} {'ours':>12} {'processor':>14}   verdict")
    print("-" * 62)
    print(f"{f'{n_frames}f {w}x{h}':<20} {ours:>12} {actual:>14}   "
          f"{'ok' if ok else 'MISMATCH'}")
    if not ok:
        print(f"      processor grid_thw = {grid}, merge_size = {merge}")
        print("      check max_pixels first -- the processor default is not MARC's")
    return (0 if ok else 1), True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also run check B")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    args = ap.parse_args()

    print(f"config: factor={CFG.factor} max_patches={CFG.max_patches} "
          f"max_pixels={CFG.max_pixels} temporal_patch={CFG.temporal_patch}\n")

    failures, ran_a = check_resize()
    ran_b = False
    if args.full:
        fb, ran_b = check_processor(args.model)
        failures += fb

    print()
    if failures:
        print(f"GATE FAILED -- {failures} mismatch(es). Do not proceed to phase 1.")
        return 1
    if not (ran_a or ran_b):
        print("GATE INCONCLUSIVE -- nothing was actually checked.")
        print("A skipped check is not a pass. Install transformers and re-run.")
        return 2
    checked = "A" + (" and B" if ran_b else "")
    note = "" if ran_b else "  (B skipped -- run with --full on the GPU box)"
    print(f"GATE PASSED -- check {checked} agree.{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
