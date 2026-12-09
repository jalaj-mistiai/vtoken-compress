"""The sweep: one grid, one CSV, every figure in the post.

Holds everything fixed except how many temporal slices survive.

Per sample it produces:
    stock      the model's own untouched pipeline          (the control)
    identity   our pipeline with nothing compressed        (must match stock)
    ...        every compressor x policy x ratio above 1

If identity does not match stock, our plumbing is adding error and no
other row can be believed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .compress import REGISTRY as COMPRESSORS, Identity, compress as do_compress
from .data import QADataset
from .grade import Grader, grader_for
from .model import VLM, Generation
from .position import REGISTRY as POLICIES, Compact
from .types import RunResult, Sample, VisualTokens

# 32 slices -> 1 slice is MARC's 3,840 -> 120.
DEFAULT_RATIOS = [1, 2, 4, 8, 16, 32]


@dataclass
class SweepConfig:
    ratios: Sequence[int] = field(default_factory=lambda: list(DEFAULT_RATIOS))
    compressors: Sequence[str] = ("cosine_merge", "uniform_drop")
    policies: Sequence[str] = ("compact",)
    grader: Grader | None = None      # None -> the sample's own, else per-qtype
    include_stock: bool = True
    verbose: bool = True
    # called with all results so far after each sample, for checkpointing
    on_sample: Callable[[list[RunResult]], None] | None = None


def run_sweep(
    model: VLM, dataset: QADataset, cfg: SweepConfig | None = None
) -> list[RunResult]:
    """Every (sample x compressor x policy x ratio) combination.

    The vision tower runs once per sample and its output is reused across
    the grid: it does not depend on the compression target.
    """
    cfg = cfg or SweepConfig()
    _check_names(cfg)
    prefix = "stub:" if model.is_stub else ""
    samples = list(dataset)
    ratios = sorted({int(r) for r in cfg.ratios if int(r) > 1})

    if cfg.verbose:
        per = 1 + int(cfg.include_stock) + len(cfg.compressors) * len(cfg.policies) * len(ratios)
        print(
            f"sweep: {len(samples)} samples x {per} rows = {len(samples) * per} rows"
            + ("   [STUB MODEL, not a result]" if model.is_stub else "")
        )

    results: list[RunResult] = []
    for i, sample in enumerate(samples, start=1):
        tokens = model.encode_video(sample)
        grader = cfg.grader or grader_for(sample)

        def row(name: str, policy: str, ratio: int, out_tokens: VisualTokens | None,
                gen: Generation) -> RunResult:
            return RunResult(
                sample_id=sample.sample_id,
                qtype=sample.qtype,
                compressor=prefix + name,
                policy=policy,
                target_ratio=ratio,
                n_slices_in=tokens.n_slices,
                n_slices_out=out_tokens.n_slices if out_tokens is not None else tokens.n_slices,
                n_tokens_in=tokens.n,
                n_tokens_out=out_tokens.n if out_tokens is not None else gen.n_visual_tokens,
                correct=grader.grade(sample, gen.text),
                predicted=gen.text[:200],
                prefill_ms=gen.prefill_ms,
                decode_ms=gen.decode_ms,
                n_new_tokens=gen.n_new_tokens,
                peak_vram_mb=gen.peak_vram_mb,
                category=str(sample.meta.get("category", "")),
            )

        # 1x through our own pipeline
        same = do_compress(tokens, Identity(), tokens.n_slices, Compact())
        results.append(row("identity", "none", 1, same, model.answer(sample, same)))

        # compressed rows. Short clips can map several ratios to the same
        # slice count; the model is only run once for each distinct input.
        cache: dict[tuple[str, str, int], tuple[VisualTokens, Generation]] = {}
        for comp_name in cfg.compressors:
            for pol_name in cfg.policies:
                for ratio in ratios:
                    k = max(1, int(np.floor(tokens.n_slices / ratio + 0.5)))
                    key = (comp_name, pol_name, k)
                    if key not in cache:
                        squeezed = do_compress(
                            tokens, COMPRESSORS[comp_name](), k, POLICIES[pol_name]()
                        )
                        cache[key] = (squeezed, model.answer(sample, squeezed))
                    squeezed, gen = cache[key]
                    results.append(row(comp_name, pol_name, ratio, squeezed, gen))

        # the control, last so it cannot disturb the encode context
        if cfg.include_stock:
            results.append(row("stock", "none", 1, None, model.answer_stock(sample)))

        if cfg.on_sample is not None:
            cfg.on_sample(results)
        if cfg.verbose and (i % 10 == 0 or i == len(samples)):
            print(f"  {i}/{len(samples)} samples")

    return results


def _check_names(cfg: SweepConfig) -> None:
    for comp in cfg.compressors:
        if comp not in COMPRESSORS:
            raise KeyError(f"unknown compressor {comp!r}; have {sorted(COMPRESSORS)}")
    for pol in cfg.policies:
        if pol not in POLICIES:
            raise KeyError(f"unknown policy {pol!r}; have {sorted(POLICIES)}")


def check_control(results: Iterable[RunResult]) -> tuple[bool, str]:
    """Does our uncompressed pipeline agree with the model's own?

    Compares the `identity` row against the `stock` row for every sample.
    Returns (ok, message). Call this before believing any other row.
    """
    rows = list(results)
    stock = {r.sample_id: r for r in rows if r.compressor.endswith("stock")}
    ident = {r.sample_id: r for r in rows if r.compressor.endswith("identity")}
    shared = sorted(set(stock) & set(ident))
    if not shared:
        return False, "no stock rows to compare against; run with include_stock=True"

    same_text = sum(
        _norm(stock[s].predicted) == _norm(ident[s].predicted) for s in shared
    )
    same_verdict = sum(stock[s].correct == ident[s].correct for s in shared)
    n = len(shared)
    ok = same_verdict == n
    msg = (
        f"identity vs stock on {n} samples: identical text {same_text}/{n}, "
        f"same verdict {same_verdict}/{n}"
    )
    if not ok:
        msg += "  MISMATCH: our pipeline is adding error"
    elif same_text < n:
        msg += "  (verdicts agree; wording differs on some, inspect the CSV)"
    return ok, msg


def _norm(s: str) -> str:
    return " ".join(s.lower().split())
