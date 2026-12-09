#!/usr/bin/env python3
"""GPU gate. Run this before believing any sweep output.

    python scripts/smoke_gpu.py --video /path/to/clip.mp4

Two checks carry the weight:

  3. At 1x, our hand-driven pipeline must give the SAME answer as the
     model's own generate(). If not, every compressed number measures our
     plumbing instead of the method.

  4. Our position ids must actually reach the model. The first version of
     this repo passed them to generate(), which silently threw them away;
     the model still produced plausible text. This check changes the
     positions and requires the model's output scores to move.

Both failures are silent. You get reasonable text, not an exception.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtoken.compress import CosineMerge, UniformDrop, compress  # noqa: E402
from vtoken.position import Compact, FirstFrame, MeanTime  # noqa: E402
from vtoken.tokens import VideoConfig, count_video_tokens  # noqa: E402
from vtoken.types import QType, Sample, VisualTokens  # noqa: E402

OK, BAD = "  ok  ", " FAIL "


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--question", default="Is there a person in this video?")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--max-patches", type=int, default=128)
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        print(f"no such video: {video}")
        return 2

    import transformers

    from vtoken.model import QwenVLM

    cfg = VideoConfig(max_frames=args.max_frames, max_patches=args.max_patches)
    sample = Sample("smoke", video, args.question, "", QType.OBJECT)

    print(f"loading {args.model_id} ...")
    vlm = QwenVLM(model_id=args.model_id, cfg=cfg)
    print(f"transformers {transformers.__version__}   (record this in the post)\n")

    failures = 0

    # 1 -------------------------------------------------------------------
    print("1. vision tower")
    tokens = vlm.encode_video(sample)
    rows = int(tokens.h_index.max()) + 1
    cols = int(tokens.w_index.max()) + 1
    st = tokens.slice_t
    step = int(st[1] - st[0]) if len(st) > 1 else 0
    print(f"   {tokens.n} tokens = {tokens.n_slices} slices x {tokens.slice_len} "
          f"({rows} rows x {cols} cols), width {tokens.embeddings.shape[1]}")
    print(f"   temporal positions {int(st[0])} .. {int(st[-1])} in steps of {step}")
    ok1 = rows * cols == tokens.slice_len
    failures += not ok1
    print(f"   grid matches slice length   [{OK if ok1 else BAD}]")

    # 2 -------------------------------------------------------------------
    print("\n2. token count: formula vs reality")
    size = _video_size(video)
    if size is None:
        print("   (could not read the frame size, skipping)")
    else:
        h, w = size
        predicted = count_video_tokens(tokens.n_slices * 2, h, w, cfg)
        ok2 = predicted == tokens.n
        print(f"   raw frame {w}x{h}: formula {predicted}, model {tokens.n}   "
              f"[{OK if ok2 else 'differs'}]")
        if not ok2:
            # Informational, not blocking: the sweep always records the real
            # count. A gap here means the video reader resized frames with
            # different limits before the processor saw them.
            print("   -> not blocking. Quote measured token counts in the post, "
                  "not the formula, until this agrees.")

    # 3 -------------------------------------------------------------------
    print("\n3. our 1x pipeline vs the model's own generate()   <- decides everything")
    ours = vlm.answer(sample, tokens)
    stock = vlm.answer_stock(sample)
    match = _norm(ours.text) == _norm(stock.text)
    failures += not match
    print(f"   ours : {ours.text[:100]!r}")
    print(f"   stock: {stock.text[:100]!r}")
    print(f"   [{OK if match else BAD}]")
    if not match:
        print("   -> our inputs differ from the stock path. Fix this before anything else.")

    # 4 -------------------------------------------------------------------
    print("\n4. position ids reach the model")
    # Compare the model's final hidden state (2,048 numbers), not one output
    # score: in bfloat16 a single logit is too coarse to show a small effect.
    def with_positions(t, h, w) -> VisualTokens:
        return VisualTokens(tokens.embeddings, t, h, w, tokens.slice_len)

    zeros = np.zeros_like(tokens.t_index)
    base = vlm.probe(sample, tokens)
    noise = float(np.abs(base - vlm.probe(sample, tokens)).max())
    d_zero = float(np.abs(base - vlm.probe(sample, with_positions(zeros, zeros, zeros))).max())
    d_rev = float(np.abs(base - vlm.probe(
        sample, with_positions(tokens.t_index[::-1].copy(), tokens.h_index, tokens.w_index)
    )).max())
    d_space = float(np.abs(base - vlm.probe(
        sample, with_positions(tokens.t_index, zeros, zeros)
    )).max())
    print("   largest change in the model's final hidden state when we:")
    print(f"     feed the same input twice      {noise:9.4f}   (noise floor)")
    print(f"     zero every visual position     {d_zero:9.4f}")
    print(f"     zero only rows and columns     {d_space:9.4f}")
    print(f"     reverse only the timeline      {d_rev:9.4f}")
    ok4 = d_zero > max(10 * noise, 1e-3)
    failures += not ok4
    print(f"   positions are live   [{OK if ok4 else BAD}]")
    if not ok4:
        print("   -> destroying every position changed nothing. They are being ignored.")
    elif d_rev <= max(10 * noise, 1e-3):
        print("   note: time order alone barely matters for THIS question. Try a")
        print("   temporal question (--question) before reading much into that.")

    # 5 -------------------------------------------------------------------
    print("\n5. compression: 32x and 4x")
    one = compress(tokens, CosineMerge(), 1, Compact())
    ok5 = one.n == tokens.slice_len and one.n_slices == 1
    failures += not ok5
    g1 = vlm.answer(sample, one)
    print(f"   {tokens.n} -> {one.n} tokens ({tokens.n_slices} slices -> 1)   "
          f"[{OK if ok5 else BAD}]")
    print(f"   answer: {g1.text[:90]!r}")

    # 6 -------------------------------------------------------------------
    print("\n6. where the time goes")
    print(f"   {'':<14}{'tokens':>8}{'prefill ms':>12}{'decode ms':>11}{'new tok':>9}{'VRAM MB':>9}")
    for label, g in (("uncompressed", ours), ("32x", g1)):
        print(f"   {label:<14}{g.n_visual_tokens:>8}{g.prefill_ms:>12.0f}"
              f"{g.decode_ms:>11.0f}{g.n_new_tokens:>9}{g.peak_vram_mb:>9.0f}")
    print("   (first call includes warm-up; the sweep's averages are the real numbers)")

    # 7 -------------------------------------------------------------------
    k = max(1, tokens.n_slices // 4)
    print(f"\n7. position policies at 4x ({tokens.n_slices} -> {k} slices)   SPEC-003")
    texts, states = {}, {}
    for policy in (Compact(), FirstFrame(), MeanTime()):
        sq = compress(tokens, CosineMerge(), k, policy)
        texts[policy.name] = vlm.answer(sample, sq).text
        states[policy.name] = vlm.probe(sample, sq)
        print(f"   {policy.name:<12} t={_short(sq.slice_t)}")
        print(f"   {'':<12} {texts[policy.name][:80]!r}")
    for name in ("first_frame", "mean_time"):
        gap = float(np.abs(states[name] - states["compact"]).max())
        print(f"   hidden-state change, {name} vs compact: {gap:.4f}")
    if len(set(map(_norm, texts.values()))) > 1:
        print("   the answers differ: the position choice matters on this clip.")
    else:
        print("   same wording from all three here; the sweep measures accuracy properly.")

    # 8 -------------------------------------------------------------------
    print("\n8. baseline: dropping frames instead of merging them")
    gd = vlm.answer(sample, compress(tokens, UniformDrop(), 1, Compact()))
    print(f"   keep 1 slice of {tokens.n_slices}: {gd.text[:90]!r}")

    print()
    if failures:
        print(f"SMOKE FAILED: {failures} check(s). Do not run the sweep.")
        return 1
    print("SMOKE PASSED. The sweep is unblocked.")
    return 0


def _video_size(path: Path) -> tuple[int, int] | None:
    """(height, width) of the raw video, via whichever reader is installed."""
    try:
        import decord

        frame = decord.VideoReader(str(path))[0]
        return int(frame.shape[0]), int(frame.shape[1])
    except Exception:
        pass
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
        return (h, w) if h and w else None
    except Exception:
        return None


def _short(arr: np.ndarray, n: int = 6) -> str:
    vals = [int(v) for v in arr]
    if len(vals) <= n:
        return str(vals)
    return "[" + ", ".join(map(str, vals[:n])) + ", ...]"


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


if __name__ == "__main__":
    raise SystemExit(main())
