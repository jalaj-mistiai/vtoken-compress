"""Core data types. Dataclasses only -- no logic lives here."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np


class QType(str, Enum):
    """Question categories. The whole point of the study is that these
    may degrade at different rates under compression."""

    OBJECT = "object"      # "is anyone wearing a hard hat?"
    COUNT = "count"        # "how many people enter the bay?"
    SPATIAL = "spatial"    # "is the forklift left of the pallet?"
    TEMPORAL = "temporal"  # "does the truck arrive before the worker?"


@dataclass(frozen=True)
class Sample:
    """One (video, question, known answer) triple."""

    sample_id: str
    video_path: Path
    question: str
    answer: str
    qtype: QType
    meta: dict = field(default_factory=dict)


@dataclass
class VisualTokens:
    """Visual tokens as they sit between the vision tower and the LLM.

    The tokens are a stack of temporal SLICES. Each slice is one spatial
    grid (rows x cols) of `slice_len` tokens, and covers two video frames.
    Order is slice by slice, then row by row.

    Compression works on whole slices. That keeps every surviving token on
    a valid spatial grid, which is what the model's position encoding
    expects, and it is the unit MARC merges.

    The index arrays hold the M-RoPE coordinates RELATIVE to the start of
    the visual span, exactly as the model's own position code produces
    them. t_index is the one compression disturbs.

    numpy, not torch: the merge and the position policies then test on CPU
    with no GPU and no torch import. model.py converts at the boundary.
    """

    embeddings: np.ndarray  # (n, d) float32
    t_index: np.ndarray     # (n,) int, constant within a slice
    h_index: np.ndarray     # (n,) int
    w_index: np.ndarray     # (n,) int
    slice_len: int          # tokens per temporal slice

    def __post_init__(self) -> None:
        n = self.embeddings.shape[0]
        for name in ("t_index", "h_index", "w_index"):
            got = getattr(self, name).shape[0]
            if got != n:
                raise ValueError(f"{name} has {got} entries, embeddings has {n}")
        if self.slice_len <= 0 or n % self.slice_len != 0:
            raise ValueError(
                f"{n} tokens do not divide into slices of {self.slice_len}"
            )
        per_slice = np.asarray(self.t_index).reshape(-1, self.slice_len)
        if not (per_slice == per_slice[:, :1]).all():
            raise ValueError(
                "t_index is not constant within each slice -- the token "
                "ordering is not slice by slice as assumed"
            )

    @property
    def n(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def n_slices(self) -> int:
        return self.n // self.slice_len

    @property
    def slice_t(self) -> np.ndarray:
        """Temporal index of each slice, shape (n_slices,)."""
        return np.asarray(self.t_index)[:: self.slice_len]

    def as_slices(self) -> np.ndarray:
        """Embeddings viewed as (n_slices, slice_len, d)."""
        return self.embeddings.reshape(self.n_slices, self.slice_len, -1)


@dataclass(frozen=True)
class MergePlan:
    """Which source SLICES form each output slice.

    groups[i]   source slice indices that become output slice i
    weights[i]  how much each source slice contributes; None = equal mean
    dropped     source slices thrown away entirely (frame subsampling)

    Separating the plan from its application is what lets a position
    policy be swapped without re-running the merge.
    """

    groups: list[list[int]]
    weights: list[list[float]] | None = None
    dropped: list[int] = field(default_factory=list)

    @property
    def n_out(self) -> int:
        return len(self.groups)

    def validate(self, n_in: int) -> None:
        seen = [idx for g in self.groups for idx in g] + list(self.dropped)
        if sorted(seen) != list(range(n_in)):
            raise ValueError(
                f"plan does not partition {n_in} slices "
                f"(covered {len(seen)}, unique {len(set(seen))})"
            )
        if any(len(g) == 0 for g in self.groups):
            raise ValueError("plan contains an empty group")
        if self.weights is not None:
            if len(self.weights) != len(self.groups):
                raise ValueError("weights and groups differ in length")
            for g, w in zip(self.groups, self.weights):
                if len(g) != len(w):
                    raise ValueError("a weight list does not match its group")
                if abs(sum(w) - 1.0) > 1e-6:
                    raise ValueError(f"weights sum to {sum(w):.6f}, not 1")


@dataclass(frozen=True)
class RunResult:
    """One row per (sample x configuration). Serialises straight to CSV."""

    sample_id: str
    qtype: QType
    compressor: str
    policy: str
    target_ratio: int       # requested: 1, 2, 4 ... 32
    n_slices_in: int
    n_slices_out: int
    n_tokens_in: int
    n_tokens_out: int
    correct: bool
    predicted: str
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    n_new_tokens: int = 0
    peak_vram_mb: float = 0.0
    category: str = ""      # a benchmark's own sub-type, e.g. "direction"

    @property
    def ratio(self) -> float:
        """Compression actually achieved, which can differ from the request
        on short clips."""
        return self.n_tokens_in / max(self.n_tokens_out, 1)
