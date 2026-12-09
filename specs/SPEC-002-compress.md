# SPEC-002 — Compression

> Revised after the first GPU run. The first version merged neighbouring
> tokens in the flat sequence, which are mostly side-by-side patches inside
> one frame. That scrambles the spatial grid and is not what MARC does.
> Compression now acts on whole temporal slices.

## Intent

Reduce visual tokens without learnable parameters, by merging or dropping
whole temporal slices, so that every surviving token still sits on a valid
spatial grid. 32 slices of 120 tokens become 1 slice of 120: MARC's
3,840 to 120.

## Interface

```python
class Compressor(ABC):
    name: str
    def plan(self, tokens: VisualTokens, target_slices: int) -> MergePlan

apply_plan(tokens, plan, policy) -> VisualTokens
compress(tokens, compressor, target_slices, policy) -> VisualTokens
```

A compressor returns a **plan** over slices, not tokens. Timestamps are
assigned separately (SPEC-003).

## Behaviour

1. The unit is the temporal slice. Output is always `k x slice_len` tokens
   and `slice_len` never changes.
2. Merging is position-wise: output token (row, col) mixes only source
   tokens at (row, col). Spatial coordinates are copied unchanged.
3. Every plan accounts for every source slice exactly once, in a group or in
   `dropped`. `MergePlan.validate` enforces it.
4. `target_slices >= n_slices` is a no-op. `target_slices < 1` raises.
5. An unmerged slice passes through **bit for bit**. The 1x control depends
   on this.
6. `CosineMerge` joins only neighbours in time, so the order of events
   survives. Ties break leftmost; the result is deterministic.
6a. Similarity follows the paper's Eq. 3: the cosine between patches at the
   same grid position, averaged over the grid (`patch_similarity`). It is
   not the cosine of the flattened grids.
6b. `CosineMerge(window=m)` merges inside windows of `m` slices first, each
   window keeping its share and at least one slice, then across windows
   only if the budget is still not met. `cosine_merge_w4` is `m = 4`.
7. `CosineMerge(weighting="sequential")`, the default, averages the two
   *current* slices at each step, so sources are weighted unequally: four
   slices to one give `[.125, .125, .25, .5]`. Later frames dominate.
8. `CosineMerge(weighting="flat")` keeps the same grouping but weights every
   source slice equally.
9. `UniformDrop` keeps evenly spaced real slices and discards the rest. This
   is "just sample fewer frames".
10. `UniformMerge` averages equal runs with no similarity test.
11. 256 slices of 120 tokens merge in seconds.

## Acceptance

| clause | test |
| --- | --- |
| 1, 2 | `test_output_is_whole_slices_on_the_original_grid`, `test_merge_is_position_wise` |
| 3 | `test_every_plan_accounts_for_every_slice`, `test_a_plan_that_loses_a_slice_is_rejected` |
| 4 | `test_target_at_or_above_n_is_a_noop`, `test_target_below_one_is_rejected` |
| 5 | `test_identity_is_bit_for_bit` |
| 6 | `test_cosine_merge_only_joins_neighbours_in_time`, `test_cosine_merge_is_deterministic` |
| 7 | `test_sequential_merge_weights_sources_unequally` |
| 8 | `test_flat_weighting_counts_every_slice_equally` |
| 9 | `test_uniform_drop_keeps_real_slices_and_discards_the_rest` |
| 10 | `test_uniform_merge_uses_equal_runs` |
| 11 | `test_merge_is_fast_at_real_sizes` |

## Open

- **Window size.** The paper merges inside windows of `m` frames first
  (Eq. 2) and never states `m`. `cosine_merge` uses one window;
  `cosine_merge_w4` uses windows of 4 slices. Run both and report whether
  it matters.
- **What a "frame" is.** The paper merges frame embeddings. The vision
  tower emits one slice per two frames, so the slice is the only unit
  available here. Until the authors' code says otherwise, write "a
  MARC-style merge", not "MARC's merge".
- Sequential vs flat weighting: settle by running both, not by argument.
