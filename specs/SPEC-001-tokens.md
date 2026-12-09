# SPEC-001 — Token counting

## Intent

Every number in the study is a ratio of token counts. If counting is wrong,
the x-axis is wrong and nothing downstream can be trusted. This module must
agree *exactly* with the real Qwen processor, not approximately.

## Interface

```python
smart_resize(height, width, cfg) -> (h_bar, w_bar)
grid_shape(height, width, cfg)   -> (rows, cols)     # in 28px patches
tokens_per_slice(h, w, cfg)      -> int
n_slices(n_frames, cfg)          -> int
count_video_tokens(n_frames, h, w, cfg) -> int
```

## Behaviour

1. `smart_resize` snaps to multiples of `cfg.factor` (28 = patch 14 × merge 2).
2. The initial snap **rounds**; the over-cap branch **floors**; the
   under-floor branch **ceils**. Three different operations, deliberately.
3. Both rescale branches read the **raw** height/width, not the snapped ones.
4. Output is never below one `factor` in either dimension.
5. Aspect ratios beyond `cfg.max_ratio` raise `ValueError`.
6. `n_slices` **pads** an odd frame count rather than dropping the remainder.
7. `count_video_tokens` = `n_slices × tokens_per_slice`.
8. The caps are configuration, not law. Changing `max_patches` moves every
   count with it.

## Acceptance

| clause | test |
| --- | --- |
| 1, 4 | `test_resize_always_lands_on_the_grid` |
| 2, 3 | `test_tokens_per_slice` (4:3 = 117 only holds if floors are right) |
| 2 | `test_small_frame_uses_the_ceil_branch` |
| 5 | `test_absurd_ratio_is_rejected` |
| 6 | `test_odd_frames_are_padded_not_dropped` |
| 7 | `test_marcs_headline_number` (64 frames 16:9 = 3,840) |
| 8 | `test_changing_the_cap_moves_everything` |

External: `scripts/verify_tokens.py` compares against transformers'
`smart_resize` (check A) and `AutoProcessor` output (check B). A skipped
check reports **INCONCLUSIVE**, never pass.

## Open

- MARC's exact `max_pixels` is assumed to be 128×28×28. **Confirm against
  the paper before publishing any ratio.** If it differs, every token count
  in the post shifts and the 117/120 examples change with it.
