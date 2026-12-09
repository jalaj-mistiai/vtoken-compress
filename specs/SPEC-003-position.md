# SPEC-003 — Temporal positions

> **This is the repo's open question.** The paper does not specify it.

## Intent

Merge 32 slices into one and M-RoPE still needs a temporal coordinate for
it. The choice is unspecified in MARC, and choosing wrong produces
*plausible wrong numbers* rather than a crash: it would look exactly like
"compression hurts temporal questions" when it was our own choice.

## Interface

```python
class PositionPolicy(ABC):
    name: str
    def assign(self, slice_t: np.ndarray, plan: MergePlan) -> np.ndarray
```

A policy sees the temporal index of every source slice and returns one
index per output slice. Spatial coordinates are never its business.

## Behaviour

1. Output has one entry per output slice.
2. `FirstFrame`: the earliest timestamp in the group. Absolute times stay
   honest; apparent duration collapses.
3. `MeanTime`: the mean timestamp, rounded half up. Faithful to "this slice
   covers that span", but produces gaps never seen in pretraining.
4. `Compact`: renumber at the model's native spacing. The result looks like
   an uncompressed clip that simply has fewer slices.
5. **With nothing merged, every policy returns the model's own positions.**
   This is what makes the 1x control exact.
6. Timestamps stay strictly increasing for every compressor and policy.

## Acceptance

| clause | test |
| --- | --- |
| 2, 3, 4 | `test_policies_disagree_as_designed` |
| 2 vs 4 | `test_compact_erases_duration_first_frame_does_not` |
| 3 | `test_mean_time_never_gives_two_slices_the_same_timestamp` |
| 5 | `test_every_policy_returns_the_models_positions_when_nothing_merges` |
| 6 | `test_timestamps_stay_strictly_increasing` |

On GPU, `scripts/smoke_gpu.py` check 4 proves positions reach the model at
all. The first version of this repo passed them to `generate()`, which
discards them; three different policies then produced identical text and
that was the clue.

## Open: do not close this by picking a default

**The question:** which policy, and how much does it matter?

**What settles it:** run the sweep with `--policies compact first_frame`
at minimum, on the same samples, and compare the temporal column
(`make_figures.py` draws it as figure 4).

**What to report:** the gap between policies, whichever wins. A large gap
means the paper's silence is a real reproducibility problem. A small gap
means the result is robust to the choice, which strengthens everything else.

**What would be dishonest:** running one policy, seeing temporal accuracy
fall, and reporting it as a property of compression.
