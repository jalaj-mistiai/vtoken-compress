#!/usr/bin/env python3
"""Download TempCompass and convert it to this repo's manifest format.

    python scripts/fetch_tempcompass.py --root ~/data/tempcompass --per-category 20

What it does, in order:
    1. downloads the question file (small) and the videos (one zip, ~420 MB)
       from the Hugging Face hub
    2. unzips the videos under <root>/videos
    3. converts every question into one line of JSONL in the same format
       the sweep already reads
    4. reports what it found, so the format is checked on the real files
       and not assumed

Nothing is written inside the repository: benchmark files stay under
--root. Re-running is safe; finished downloads are reused.

Then:
    python scripts/run_sweep.py --model qwen \
        --data ~/data/tempcompass/tempcompass_mc.jsonl \
        --video-root ~/data/tempcompass/videos --out results/tempcompass.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtoken.benchmarks import (  # noqa: E402
    TEMPCOMPASS_TASKS, attach_videos, category_counts, index_videos,
    stratified, tempcompass_record, unique_ids,
)

REPO = "lmms-lab/TempCompass"
ZIP_NAME = "tempcompass_videos.zip"
SHORT = {"multi-choice": "mc", "yes_no": "yesno"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="~/data/tempcompass",
                    help="where the benchmark lives; must be outside the repo")
    ap.add_argument("--task", choices=TEMPCOMPASS_TASKS, default="multi-choice")
    ap.add_argument("--per-category", type=int, default=None,
                    help="keep this many questions per category (a quick first pass)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--skip-videos", action="store_true",
                    help="convert the questions only; do not download the zip")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[1]
    if root == repo_root or repo_root in root.parents:
        print(f"refusing: {root} is inside the repository. Pick a folder outside it.")
        return 2
    root.mkdir(parents=True, exist_ok=True)

    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        print(f"missing dependency: {exc}\n  uv pip install pyarrow huggingface_hub")
        return 2

    # 1. questions ---------------------------------------------------------
    print(f"1. questions: {args.repo} / {args.task}")
    qfile = hf_hub_download(
        args.repo, f"{args.task}/test-00000-of-00001.parquet",
        repo_type="dataset", local_dir=root / "hub",
    )
    rows = pq.read_table(qfile).to_pylist()
    print(f"   {len(rows)} rows, columns {sorted(rows[0])}")
    print(f"   first raw row: {rows[0]!r}")

    records, bad = [], []
    for row in rows:
        try:
            records.append(tempcompass_record(row, task=args.task))
        except ValueError as exc:
            bad.append(str(exc))
    records = unique_ids(records)
    print(f"   converted {len(records)}, could not convert {len(bad)}")
    for msg in bad[:5]:
        print(f"     ! {msg[:160]}")

    # 2. videos ------------------------------------------------------------
    video_dir = root / "videos"
    if not args.skip_videos:
        print(f"\n2. videos -> {video_dir}")
        already = video_dir.exists() and len(index_videos(video_dir)) > 0
        if not already:
            zpath = hf_hub_download(args.repo, ZIP_NAME, repo_type="dataset",
                                    local_dir=root / "hub")
            video_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                _safe_extract(zf, video_dir)
        videos = index_videos(video_dir)
        print(f"   {len(videos)} video files found")
        records, missing = attach_videos(records, videos)
        print(f"   questions with a video: {len(records)}; "
              f"video ids with no file: {len(missing)}")
        for vid in missing[:5]:
            print(f"     ! no file for {vid}")
    else:
        print("\n2. videos skipped (--skip-videos)")

    # 3. manifest ----------------------------------------------------------
    full = len(records)
    if args.per_category:
        records = stratified(records, args.per_category, args.seed)
    tag = SHORT[args.task] + (f"_{args.per_category}per" if args.per_category else "")
    out = root / f"tempcompass_{tag}.jsonl"
    with out.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n3. manifest: {out}")
    print(f"   {len(records)} questions (of {full})")
    for cat, n in category_counts(records).items():
        print(f"     {cat:<18}{n:>5}")
    if records:
        r = records[0]
        print("\n   first question as the model will see it:")
        for line in r["question"].splitlines():
            print(f"     | {line}")
        print(f"   expected answer: {r['answer']!r}   options: {r['meta'].get('options')}")
        print(f"   video: {r['video_path']}")

    if not records:
        print("\nNOTHING USABLE. Paste this output back before going further.")
        return 1
    print("\nFETCH DONE. Paste this output back before running the sweep.")
    return 0


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract, refusing any entry that would land outside dest."""
    dest = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if dest != target and dest not in target.parents:
            raise SystemExit(f"unsafe path in zip: {member.filename}")
    zf.extractall(dest)


if __name__ == "__main__":
    raise SystemExit(main())
