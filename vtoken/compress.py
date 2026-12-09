"""Token compressors.

Compression works on whole temporal SLICES. A clip of 32 slices x 120
tokens is reduced by merging or dropping slices, so 3,840 tokens become
120 when 32 slices become 1. The spatial grid inside a slice is never
touched, which keeps every surviving token at a valid (row, col) position.

Every compressor only decides WHICH slices group together. It returns a
MergePlan. Turning the plan into tokens, and deciding what timestamp each
merged slice claims, happens in apply_plan using a PositionPolicy.

None of these have learnable parameters. That is the point of the method.

How CosineMerge follows the MARC paper (arXiv 2510.07915, Sec. 3.2.1):

    Eq. 3  similarity of two frames = cosine between patches at the same
           grid position, averaged over the grid          -> patch_similarity
    Eq. 4  merged frame = plain mean of the two           -> sequential weights
           "iteratively merge the two most similar
            consecutive frame embeddings"                 -> most similar first
    Eq. 2  frames are first split into windows of m       -> window=...
    Eq. 5  each window keeps its share, at least one;
           then "a light cross segment merge" if needed   -> second stage

What the paper does NOT state, so this code has to choose and the sweep
has to report:
    * the window size m (default here: one window, i.e. no windowing)
    * whether a "frame" is a raw frame or the 2-frame slice the vision
      tower emits (here: the slice, the only unit available at this point)
    * what timestamp a merged frame carries (see position.py)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from .position import Compact, PositionPolicy
from .types import MergePlan, VisualTokens


class Compressor(ABC):
    """Decides which source slices merge together."""

    name: str = "base"

    @abstractmethod
    def plan(self, tokens: VisualTokens, target_slices: int) -> MergePlan:
        """Return a plan reducing the clip to at most target_slices slices."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{self.name}>"


def _identity_plan(n_slices: int) -> MergePlan:
    return MergePlan(groups=[[i] for i in range(n_slices)])


def _check_target(target_slices: int) -> None:
    if target_slices < 1:
        raise ValueError(f"target_slices must be >= 1, got {target_slices}")


def patch_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """MARC Eq. 3: cosine between same-position patches, averaged.

    a and b are (patches, d). This is not the cosine of the flattened
    grids: there one bright patch can dominate, here every grid position
    gets an equal vote.
    """
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + eps
    return float((num / den).mean())


# --------------------------------------------------------------------------
# implementations
# --------------------------------------------------------------------------


class Identity(Compressor):
    """No compression. This is the 1x row."""

    name = "identity"

    def plan(self, tokens: VisualTokens, target_slices: int) -> MergePlan:
        return _identity_plan(tokens.n_slices)


class UniformDrop(Compressor):
    """Keep evenly spaced slices and throw the rest away.

    This is "just sample fewer frames", the first thing any reader will
    ask about. If merging cannot beat it, the merge is not earning its
    place.
    """

    name = "uniform_drop"

    def plan(self, tokens: VisualTokens, target_slices: int) -> MergePlan:
        _check_target(target_slices)
        n = tokens.n_slices
        if target_slices >= n:
            return _identity_plan(n)
        chunks = np.array_split(np.arange(n), target_slices)
        keep = [int(c[len(c) // 2]) for c in chunks]
        kept = set(keep)
        return MergePlan(
            groups=[[k] for k in keep],
            dropped=[i for i in range(n) if i not in kept],
        )


class UniformMerge(Compressor):
    """Average equal-sized runs of neighbouring slices.

    Same budget as CosineMerge but with no similarity test, so the gap
    between the two isolates what similarity-based grouping buys.
    """

    name = "uniform_merge"

    def plan(self, tokens: VisualTokens, target_slices: int) -> MergePlan:
        _check_target(target_slices)
        n = tokens.n_slices
        if target_slices >= n:
            return _identity_plan(n)
        chunks = np.array_split(np.arange(n), target_slices)
        return MergePlan(groups=[c.tolist() for c in chunks])


class CosineMerge(Compressor):
    """MARC-style merge: repeatedly collapse the most similar ADJACENT slices.

    Only neighbours in time may merge, so the order of events survives
    even though their durations do not. Ties break leftmost, so the result
    is deterministic.

    window=None (default): one window covering the whole clip.
    window=m: merge inside windows of m slices first, each keeping its
        share and at least one slice, then merge across windows only if
        the budget still is not met. This guarantees every stretch of the
        clip keeps a representative. Without it, a static scene can
        swallow most of the timeline into one group.

    weighting="sequential" (default, the paper's Eq. 4): each merge is a
        plain mean of the two CURRENT slices, so sources are weighted
        unequally. Four slices to one give [.125, .125, .25, .5].
    weighting="flat": same grouping, every source slice counts equally.
    """

    name = "cosine_merge"
    default_window: int | None = None

    def __init__(
        self, weighting: str = "sequential", window: int | None = None,
        eps: float = 1e-8,
    ) -> None:
        if weighting not in ("sequential", "flat"):
            raise ValueError(f"unknown weighting {weighting!r}")
        if window is not None and window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.weighting = weighting
        self.window = window if window is not None else self.default_window
        self.eps = eps

    def plan(self, tokens: VisualTokens, target_slices: int) -> MergePlan:
        _check_target(target_slices)
        n = tokens.n_slices
        if target_slices >= n:
            return _identity_plan(n)

        state = _MergeState(tokens.as_slices().astype(np.float64), self.eps)

        if self.window and self.window < n:
            # stage 1: inside each window, down to that window's share
            state.window_of = [i // self.window for i in range(n)]
            sizes: dict[int, int] = {}
            for w in state.window_of:
                sizes[w] = sizes.get(w, 0) + 1
            budget = {
                w: max(1, math.ceil(size * target_slices / n))
                for w, size in sizes.items()
            }
            live = dict(sizes)

            def inside(j: int) -> bool:
                w = state.window_of[j]
                return w == state.window_of[j + 1] and live[w] > budget[w]

            while True:
                j = state.best_pair(inside)
                if j is None:
                    break
                live[state.window_of[j]] -= 1
                state.merge(j)

        # stage 2: across the whole clip until the budget is met
        while len(state.rows) > target_slices:
            j = state.best_pair(lambda _j: True)
            state.merge(j)

        return MergePlan(
            groups=state.groups,
            weights=state.weights if self.weighting == "sequential" else None,
        )


class WindowedCosineMerge(CosineMerge):
    """CosineMerge with windows of 4 slices (8 frames at 1 fps).

    The paper does not give its window size, so 4 is a choice, not a
    reproduction. Run it beside `cosine_merge` to see whether windowing
    matters.
    """

    name = "cosine_merge_w4"
    default_window = 4


class _MergeState:
    """Live slices during a merge, with similarities kept up to date.

    After a merge only the two pairs touching the merged slice change, so
    only those are recomputed.
    """

    def __init__(self, slices: np.ndarray, eps: float) -> None:
        n = slices.shape[0]
        self.eps = eps
        self.rows = [slices[i] for i in range(n)]
        self.groups: list[list[int]] = [[i] for i in range(n)]
        self.weights: list[list[float]] = [[1.0] for _ in range(n)]
        self.window_of: list[int] = [0] * n
        self.sims = [self._sim(i, i + 1) for i in range(n - 1)]

    def _sim(self, a: int, b: int) -> float:
        return patch_similarity(self.rows[a], self.rows[b], self.eps)

    def best_pair(self, allowed: Callable[[int], bool]) -> int | None:
        """Index j of the most similar allowed pair (j, j+1); leftmost on ties."""
        best, best_j = -math.inf, None
        for j, s in enumerate(self.sims):
            if s > best and allowed(j):
                best, best_j = s, j
        return best_j

    def merge(self, j: int) -> None:
        self.rows[j] = (self.rows[j] + self.rows[j + 1]) / 2.0
        self.weights[j] = (
            [w / 2.0 for w in self.weights[j]] + [w / 2.0 for w in self.weights[j + 1]]
        )
        self.groups[j] = self.groups[j] + self.groups[j + 1]
        del self.rows[j + 1], self.weights[j + 1], self.groups[j + 1]
        del self.window_of[j + 1]
        del self.sims[j]
        if j < len(self.rows) - 1:
            self.sims[j] = self._sim(j, j + 1)
        if j > 0:
            self.sims[j - 1] = self._sim(j - 1, j)


# --------------------------------------------------------------------------
# applying a plan
# --------------------------------------------------------------------------


def apply_plan(
    tokens: VisualTokens,
    plan: MergePlan,
    policy: PositionPolicy | None = None,
) -> VisualTokens:
    """Turn a MergePlan into actual tokens.

    Merging is position-wise: token (row, col) of the output slice is the
    weighted average of token (row, col) across the source slices. The
    spatial coordinates are copied unchanged; only the temporal index is
    assigned by the policy.

    A slice that is not merged with anything is passed through untouched,
    bit for bit. The 1x control depends on that.
    """
    policy = policy or Compact()
    n_in = tokens.n_slices
    plan.validate(n_in)

    slices = tokens.as_slices()
    s, d = tokens.slice_len, slices.shape[-1]
    out = np.empty((plan.n_out, s, d), dtype=tokens.embeddings.dtype)

    for i, group in enumerate(plan.groups):
        if len(group) == 1:
            out[i] = slices[group[0]]
        elif plan.weights is None:
            out[i] = slices[group].astype(np.float64).mean(axis=0)
        else:
            w = np.asarray(plan.weights[i], dtype=np.float64)
            out[i] = np.tensordot(w, slices[group].astype(np.float64), axes=1)

    first = [g[0] for g in plan.groups]
    h = np.asarray(tokens.h_index).reshape(n_in, s)[first].reshape(-1)
    w_idx = np.asarray(tokens.w_index).reshape(n_in, s)[first].reshape(-1)
    t = np.repeat(np.asarray(policy.assign(tokens.slice_t, plan)), s)

    return VisualTokens(
        embeddings=out.reshape(-1, d),
        t_index=t,
        h_index=h,
        w_index=w_idx,
        slice_len=s,
    )


def compress(
    tokens: VisualTokens,
    compressor: Compressor,
    target_slices: int,
    policy: PositionPolicy | None = None,
) -> VisualTokens:
    """plan + apply, the call the sweep actually makes."""
    return apply_plan(tokens, compressor.plan(tokens, target_slices), policy)


REGISTRY: dict[str, type[Compressor]] = {
    Identity.name: Identity,
    UniformDrop.name: UniformDrop,
    UniformMerge.name: UniformMerge,
    CosineMerge.name: CosineMerge,
    WindowedCosineMerge.name: WindowedCosineMerge,
}
