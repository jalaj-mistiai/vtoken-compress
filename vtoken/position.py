"""Temporal position policies.

The paper does not say what temporal coordinate a merged slice should
carry. Merge 32 slices into one and M-RoPE still needs a t value for it:
the first slice's? the mean? a fresh compacted index?

Pick wrong and the model's sense of time is quietly scrambled, which looks
exactly like "compression hurts temporal questions". That would be your own
bug reported as a finding, so the sweep runs at least two of these and
reports the difference.

A policy works on SLICES: it receives the temporal index of every source
slice and returns one index per output slice. The spatial coordinates are
never touched, because compression never changes the grid.

All three policies return the model's own positions when nothing is
merged. That is what makes the 1x control exact.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .types import MergePlan


class PositionPolicy(ABC):
    """Assigns a temporal index to each output slice."""

    name: str = "base"

    @abstractmethod
    def assign(self, slice_t: np.ndarray, plan: MergePlan) -> np.ndarray:
        """Return the new temporal index, one entry per output slice."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{self.name}>"


class FirstFrame(PositionPolicy):
    """The merged slice inherits the earliest timestamp in its group.

    Keeps absolute times honest but shrinks the apparent duration of
    whatever got merged: a long still stretch collapses onto its start.
    """

    name = "first_frame"

    def assign(self, slice_t: np.ndarray, plan: MergePlan) -> np.ndarray:
        return np.array([int(slice_t[g].min()) for g in plan.groups])


class MeanTime(PositionPolicy):
    """The merged slice sits at the mean timestamp of its group.

    Most faithful to "this slice represents that span", but produces
    uneven gaps the model never saw in pretraining.
    """

    name = "mean_time"

    def assign(self, slice_t: np.ndarray, plan: MergePlan) -> np.ndarray:
        return np.array([_half_up(float(slice_t[g].mean())) for g in plan.groups])


class Compact(PositionPolicy):
    """Give the k surviving slices the model's own first k timestamps.

    The result is exactly what an uncompressed clip with only k slices
    would carry, which is what the model saw in pretraining. Reusing the
    real timestamps matters because their spacing is not perfectly even:
    it follows the sampling rate (0, 4, 9, 14 ... on a real clip).

    The cost is every real duration. The timeline becomes pure ordering.
    """

    name = "compact"

    def assign(self, slice_t: np.ndarray, plan: MergePlan) -> np.ndarray:
        return np.asarray(slice_t[: plan.n_out]).astype(int).copy()


def _half_up(x: float) -> int:
    """Round half up. Python's round() sends both 1.5 and 2.5 to 2, which
    would give two different slices the same timestamp."""
    return int(np.floor(x + 0.5))


REGISTRY: dict[str, type[PositionPolicy]] = {
    FirstFrame.name: FirstFrame,
    MeanTime.name: MeanTime,
    Compact.name: Compact,
}
