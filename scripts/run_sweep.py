#!/usr/bin/env python3
"""Phase 4: run the grid, write results.csv.

    # wiring check, no GPU, about a second
    python scripts/run_sweep.py --model stub --data data/public/smoke.jsonl

    # the real thing
    python scripts/run_sweep.py \
        --model qwen --data data/public/qa.jsonl --video-root /data/videos \
        --policies compact first_frame --out results/public.csv

    # a research benchmark (see scripts/fetch_tempcompass.py)
    python scripts/run_sweep.py \
        --model qwen --data ~/data/tempcompass/tempcompass_mc.jsonl \
        --video-root ~/data/tempcompass/videos --out results/tempcompass.csv

Results are written to disk after every sample, so an interrupted run
keeps everything it finished.

Stub rows are stamped `stub:` in the compressor column and are never a
result. The run refuses to overwrite a real CSV with stub output.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtoken.data import InternalQA, PublicQA  # noqa: E402
from vtoken.grade import REGISTRY as GRADERS  # noqa: E402
from vtoken.metrics import (  # noqa: E402
    accuracy_table, format_table, has_categories, write_csv,
)
from vtoken.sweep import DEFAULT_RATIOS, SweepConfig, check_control, run_sweep  # noqa: E402
from vtoken.tokens import VideoConfig  # noqa: E402
from vtoken.types import QType  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["stub", "qwen"], default="stub")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--data", required=True, help="jsonl manifest")
    ap.add_argument("--track", choices=["public", "internal"], default="public")
    ap.add_argument("--video-root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--qtypes", nargs="*", default=None,
                    choices=[q.value for q in QType])
    ap.add_argument("--ratios", nargs="*", type=int, default=DEFAULT_RATIOS,
                    help="compression ratios; 32 turns 32 slices into 1")
    ap.add_argument("--compressors", nargs="*",
                    default=["cosine_merge", "uniform_drop"])
    ap.add_argument("--policies", nargs="*", default=["compact"])
    ap.add_argument("--grader", choices=sorted(GRADERS), default=None,
                    help="override the per-qtype default")
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--fps", type=float, default=1.0,
                    help="frames sampled per second; 1.0 is the MARC setting")
    ap.add_argument("--max-patches", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-stock", action="store_true",
                    help="skip the stock control row (not recommended)")
    ap.add_argument("--out", default="results/results.csv")
    args = ap.parse_args()

    cfg = VideoConfig(fps=args.fps, max_frames=args.max_frames,
                      max_patches=args.max_patches)
    qtypes = {QType(q) for q in args.qtypes} if args.qtypes else None
    ds_cls = PublicQA if args.track == "public" else InternalQA
    dataset = ds_cls(args.data, video_root=args.video_root,
                     limit=args.limit, qtypes=qtypes)

    if args.model == "stub":
        from vtoken.model import StubVLM

        model = StubVLM()
        print("!! STUB MODEL: wiring check only, these are not measurements\n")
    else:
        from vtoken.model import QwenVLM

        model = QwenVLM(model_id=args.model_id, cfg=cfg,
                        max_new_tokens=args.max_new_tokens)

    out_path = Path(args.out)
    if model.is_stub and out_path.exists():
        lines = out_path.read_text().splitlines()
        if len(lines) > 1 and "stub:" not in lines[1]:
            print(f"refusing to overwrite real results at {out_path} with stub output")
            return 2

    sweep_cfg = SweepConfig(
        ratios=args.ratios,
        compressors=args.compressors,
        policies=args.policies,
        grader=GRADERS[args.grader]() if args.grader else None,
        include_stock=not args.no_stock,
        on_sample=lambda rs: write_csv(rs, out_path),
    )

    results = run_sweep(model, dataset, sweep_cfg)
    write_csv(results, out_path)

    ok, msg = check_control(results)
    print(f"\ncontrol: {msg}")

    # a benchmark brings its own sub-types; report by those when present
    by = "category" if has_categories(results) else "qtype"
    for comp in args.compressors:
        print(f"\n{comp}   (accuracy by {by})")
        print(format_table(accuracy_table(results, compressor=comp, by=by)))

    print(f"\nwrote {len(results)} rows to {out_path}")
    if not ok and not args.no_stock:
        print("\nCONTROL FAILED. Do not report these numbers.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
