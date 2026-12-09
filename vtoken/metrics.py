"""Timing, memory, and result accumulation.

Prefill and decode are timed separately and deliberately. The claim
"compression saves latency" is only true in the prefill term. Reporting
total latency alone hides the mechanism.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path

from .types import QType, RunResult


@contextmanager
def timer(sync: bool = True):
    """Wall-clock milliseconds. Yields a one-element list holding the result.

    CUDA kernels are asynchronous, so without a synchronise you time the
    launch, not the work. Silently wrong numbers, which is the worst kind.
    """
    if sync:
        _cuda_sync()
    start = time.perf_counter()
    out: list[float] = [0.0]
    try:
        yield out
    finally:
        if sync:
            _cuda_sync()
        out[0] = (time.perf_counter() - start) * 1000.0


def _cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def reset_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def peak_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 ** 2)
    except Exception:
        pass
    return 0.0


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------

COLUMNS = [f.name for f in fields(RunResult)] + ["ratio"]


def write_csv(results: Iterable[RunResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for r in results:
            d = asdict(r)
            d["qtype"] = r.qtype.value
            d["ratio"] = round(r.ratio, 4)
            writer.writerow(d)
    tmp.replace(path)  # atomic: an interrupted run never leaves half a file
    return path


def accuracy_table(
    results: Iterable[RunResult], compressor: str | None = None, by: str = "qtype"
) -> dict:
    """Accuracy by (requested ratio, group): the shape of the headline figure.

    by="qtype" groups by question type; by="category" groups by a
    benchmark's own sub-types (TempCompass: action, direction, ...).

    The stock control is excluded. The 1x row comes from `identity`. With
    `compressor` given, only that compressor's rows are used above 1x.
    """
    if by not in ("qtype", "category"):
        raise ValueError(f"by must be 'qtype' or 'category', got {by!r}")
    rows = [r for r in results if not r.compressor.endswith("stock")]
    if compressor:
        rows = [
            r for r in rows
            if r.compressor.endswith("identity") or r.compressor.endswith(compressor)
        ]
    key = (lambda r: r.qtype.value) if by == "qtype" else (lambda r: r.category)
    out: dict = {}
    for ratio in sorted({r.target_ratio for r in rows}):
        at = [r for r in rows if r.target_ratio == ratio]
        entry = {"overall": _acc(at), "n": len(at)}
        for group in sorted({key(r) for r in at} - {""}):
            entry[group] = _acc([r for r in at if key(r) == group])
        out[ratio] = entry
    return out


def has_categories(results: Iterable[RunResult]) -> bool:
    return any(r.category for r in results)


def _acc(rows: list[RunResult]) -> float:
    return sum(r.correct for r in rows) / len(rows) if rows else 0.0


def format_table(table: dict) -> str:
    """Human-readable summary for the end of a sweep."""
    order = [q.value for q in QType]
    present = {k for e in table.values() for k in e} - {"overall", "n"}
    cols = [c for c in order if c in present] + sorted(present - set(order))
    width = max([10] + [len(c) + 2 for c in cols])
    head = f"{'ratio':>6} {'n':>5} {'overall':>9}" + "".join(f"{c:>{width}}" for c in cols)
    lines = [head, "-" * len(head)]
    for ratio, e in sorted(table.items()):
        row = f"{str(ratio) + 'x':>6} {e['n']:>5} {e['overall']:>9.3f}"
        row += "".join(
            f"{e[c]:>{width}.3f}" if c in e else f"{'-':>{width}}" for c in cols
        )
        lines.append(row)
    return "\n".join(lines)
