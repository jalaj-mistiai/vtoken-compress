# SPEC-004 — Datasets, grading and the sweep

## Intent

Produce `results.csv`: one row per (sample x configuration), from which
every figure in the post is a groupby.

## Interface

```python
class QADataset(ABC):  def __iter__(self) -> Iterator[Sample]
class Grader(ABC):     def correct(self, predicted, expected) -> bool
                       def grade(self, sample, predicted) -> bool   # SPEC-006
run_sweep(model, dataset, cfg) -> list[RunResult]
check_control(results) -> (ok, message)
```

## Behaviour

### Data

1. Both tracks emit identical `Sample` objects, so one harness runs both.
2. `InternalQA` **raises** if its manifest is inside the repo tree. The data
   policy is executable, not aspirational.
3. A malformed line names the file and line number.
4. `limit` and `qtypes` filter without loading the whole file.

### Grading

5. Grading is programmatic. No model judges another model.
6. `YesNo` reads a verdict from the first three words, so verbose answers
   are not penalised.
7. `NumericMatch` reads digits or number words.
8. Both fall back to `Normalized` when the expected answer is not of
   their kind.
9. `results.csv` stores the **raw prediction**, so grading can be revisited
   without the GPU.

### Sweep

10. The vision tower runs **once per sample**, reused across the grid.
11. Per sample the rows are: `identity` (our pipeline, nothing compressed),
    every compressor x policy x ratio above 1, and `stock` (the model's own
    untouched pipeline).
12. A ratio `r` keeps `round(n_slices / r)` slices, at least 1. Short clips
    bottom out at one slice; the row is still written, with the ratio
    actually achieved in the `ratio` column.
13. Stub rows carry a `stub:` prefix on the compressor name.
14. An unknown compressor or policy raises `KeyError` before any work.
15. `check_control` compares `identity` against `stock` per sample. If our
    uncompressed pipeline disagrees with the model's own, no other row can
    be believed.
16. Results are written to disk after every sample, atomically.

## Acceptance

| clause | test |
| --- | --- |
| 1, 3, 4 | `test_jsonl_roundtrip`, `test_jsonl_reports_the_bad_line`, `test_limit_and_qtype_filter` |
| 2 | `test_internal_refuses_a_manifest_inside_the_repo` |
| 6, 8 | `test_yesno_forgives_verbosity`, `test_yesno_falls_back_for_non_binary` |
| 7 | `test_numeric_reads_through_prose` |
| 9, 16 | `test_csv_keeps_the_raw_prediction`, `test_on_sample_is_called_for_checkpointing` |
| 11 | `test_sweep_row_count` |
| 12 | `test_compression_hits_the_requested_ratio`, `test_short_clips_bottom_out_at_one_slice` |
| 13 | `test_every_row_is_marked_as_stub` |
| 14 | `test_unknown_names_fail_before_any_work` |
| 15 | `test_identity_agrees_with_stock`, `test_control_needs_stock_rows` |

## Open

- Grader choice shifts absolute accuracy for every configuration. Report the
  grader used; consider publishing the table under two graders to show the
  comparison is robust to it.
- Decoding is plain greedy with no repetition penalty, in both our pipeline
  and the stock control. State that in the post.
