# SPEC-006 — Research benchmarks

## Intent

Put this study's numbers beside the MARC paper's own. MARC reports six
benchmarks; this spec adds the first, TempCompass, and fixes the pattern
the others follow. It lets the post say "on the benchmark the paper used,
the untrained merge gives X at 32x, and here is the curve the paper does
not show".

## Interface

```python
# vtoken/benchmarks.py -- pure functions, no downloads
parse_options(question) -> dict[str, str]             # {"A": "left to right", ...}
tempcompass_record(row, task, post_prompt) -> dict    # one manifest line
stratified(records, per_category, seed) -> list[dict]
index_videos(root) -> dict[str, str]                  # video id -> relative path
attach_videos(records, videos) -> (usable, missing)

# vtoken/grade.py
extract_choice(predicted, options) -> str | None
class MultipleChoice(Grader)                          # name "mc"
Grader.grade(sample, predicted) -> bool               # the sweep calls this
grader_for(sample) -> Grader

# scripts/fetch_tempcompass.py --root DIR [--task ...] [--per-category N]
```

## Behaviour

### Conversion

1. A benchmark is converted **once** into the JSONL that `PublicQA` already
   reads. There is no second dataset class, so the sweep, the control and
   the figures run on a benchmark unchanged.
2. The question written to the manifest is exactly what the model is asked,
   instruction included.
3. Options are parsed whether they sit inline or on separate lines. Only a
   run that starts at `A` and continues in order counts.
4. The expected answer is stored as the letter alone. The options go in
   `meta.options`, the benchmark's sub-type in `meta.category`, and the
   grader's name in `meta.grader`.
5. A row whose answer is not one of its options, or that has no options,
   is rejected with a message, not silently kept.
6. Sample ids are unique, including two questions on one video and exact
   repeats.
7. `stratified` returns the same number of questions per category, the same
   ones for the same seed, in the original order. A category smaller than
   the request is kept whole.
8. Video files are **found**, not assumed: `index_videos` searches
   subfolders. Questions whose video is missing are dropped and counted.
9. The fetch script refuses a `--root` inside the repository.

### Grading

10. `extract_choice` reads the chosen letter from, in order: a leading
    letter (`B`, `B.`, `(B)`, `B) text`), a letter followed by its own
    option text, a letter named later (`the answer is B`), or exactly one
    option's text quoted in the answer.
11. A capital letter that merely starts a sentence is not a choice:
    "A person walks" is not option A.
12. When one option's text contains another's ("left" in "left to right"),
    the longer match counts once.
13. An answer no rule can read is **wrong**, never sent to a model judge
    (SPEC-004 clause 5). `extract_choice` returns `None` for it, so the
    share of unreadable answers can be reported.
14. A sample names its own grader in `meta.grader`; without one, the qtype
    default applies. An unknown name raises.

### Reporting

15. `results.csv` gains a `category` column. It is empty for manifests that
    have no categories.
16. When any row has a category, the sweep's summary table and Figure 1
    split by category instead of by question type.

## Acceptance

| clause | test |
| --- | --- |
| 1, 15, 16 | `test_a_benchmark_manifest_runs_through_the_sweep`, `test_tables_without_categories_are_unchanged` |
| 2, 4 | `test_record_has_the_manifest_shape`, `test_yes_no_record`, `test_record_keeps_reverse_video_ids` |
| 3 | `test_options_parse_inline`, `test_options_parse_on_separate_lines`, `test_options_need_a_run_starting_at_a` |
| 5 | `test_record_rejects_an_answer_that_is_not_an_option`, `test_record_rejects_a_question_without_options` |
| 6 | `test_same_video_different_questions_get_different_ids`, `test_unique_ids_numbers_exact_repeats` |
| 7 | `test_stratified_is_balanced_and_reproducible`, `test_stratified_keeps_small_categories_whole` |
| 8 | `test_videos_are_found_in_subfolders` |
| 10, 11 | `test_choice_is_read_from_many_phrasings`, `test_unreadable_answers_are_none` |
| 12 | `test_an_option_text_inside_another_counts_once` |
| 13, 14 | `test_mc_grader_uses_the_samples_options`, `test_mc_grader_without_a_sample`, `test_grader_for_falls_back_to_the_qtype_default`, `test_grader_for_rejects_an_unknown_name` |

Clause 9 and the download itself are checked on the GPU box by running the
script; its output is pasted back before any sweep.

## Open

- **These numbers are not directly comparable to the paper's table yet.**
  Three things differ and each must be stated wherever a number sits beside
  MARC's:
  1. *Prompt.* MARC answers with a chain-of-thought prompt and up to 1,024
     new tokens. This harness asks for the letter directly with 32. A
     chain-of-thought option on a small subset would close this.
  2. *Scoring.* The benchmark's own scorer sends unreadable answers to an
     LLM judge. This one marks them wrong. Report the unreadable share; if
     it is near zero the two scorers agree.
  3. *Which TempCompass tasks.* The paper does not say which of the four
     tasks its TempCompass number averages. Multiple-choice is run first;
     yes/no is supported.
- The file layout of the benchmark was read from the dataset page, not from
  the files. The fetch script prints what it finds; trust that output over
  this spec.
- The instruction "Please directly give the best option:" is this study's
  choice. The benchmark paper's default is a shorter "Best Option:".
- VideoMME and MVBench follow the same pattern and are not built yet.
