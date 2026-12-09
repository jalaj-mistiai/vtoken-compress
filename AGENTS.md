# Working in this repo

Instructions for coding agents (and for me in three weeks, having forgotten
everything).

## What this repo is for

**One chart**: accuracy vs compression ratio, split by question type. Does
squeezing 3,840 visual tokens to 120 hurt object questions and temporal
questions differently?

Every file exists to produce that figure honestly. A change that does not
move that goal forward is out of scope, however tidy it is.

## Non-negotiable invariants

Break any of these and the study is void, not merely buggy.

1. **The control is the model's own pipeline.** Every sample gets a `stock`
   row (untouched `generate()`) and an `identity` row (this harness, nothing
   compressed). If `check_control` reports a mismatch, nothing else in the
   CSV means anything.
1a. **Never route the compressed path through `generate()`.** It discards
   `position_ids` and the model still answers plausibly. Decoding goes
   through `QwenVLM._greedy`, and positions come from the model's own
   `get_rope_index`, never from a reimplementation.
1b. **Compression acts on whole temporal slices.** Merging tokens inside a
   slice breaks the spatial grid and is a different method.
1c. **Both paths decode by the same rules.** The repetition penalty is a
   setting on `QwenVLM`, applied in `_greedy` and in `answer_stock`. Never
   set it on one path only: the `identity` vs `stock` control is the thing
   that would silently break.
2. **Stub output is never mistakable for a measurement.** `StubVLM` stamps
   `stub:` on every compressor name. Do not remove that, do not add a flag
   to suppress it.
3. **Customer footage never enters the repo.** `InternalQA` refuses a
   manifest inside the repo tree. Do not "fix" that by relaxing the check.
4. **Graders are programmatic.** No model judges another model's answer
   here. If you want a fuzzier grader, add one to `grade.py` with tests.
4a. **An answer the grader cannot read is wrong.** It is never passed to a
   model judge and never dropped from the denominator.
4b. **Benchmark files stay outside the repo.** `fetch_tempcompass.py`
   refuses a root inside the tree; do not commit a converted manifest.
5. **`results.csv` keeps the raw prediction.** Grading decisions must be
   re-litigable without re-running the GPU.
6. **Compression is parameter-free.** If a compressor grows learnable
   weights, it belongs in a different repo and a different claim.

## Spec-driven workflow

Specs live in `specs/`. The loop is:

```
read the spec  ->  write the failing test  ->  implement  ->  test passes
                                                    |
                                          spec was wrong? amend the spec
                                          in the same change, say why
```

A spec is wrong more often than you expect. Amending it is fine; silently
implementing something else is not. Every spec has an **Acceptance** section
naming the tests that prove it.

If you change behaviour, the spec and its tests change in the same commit.

## What runs where

| | CPU, no download | GPU box |
|---|---|---|
| `pytest tests/` | yes, ~2s | yes |
| `verify_tokens.py` | check A only | `--full` for check B |
| `run_sweep.py --model stub` | yes | yes |
| `run_sweep.py --model qwen` | no | yes |
| `smoke_gpu.py` | no | yes, run this first |

Do the CPU work first. The stub exists so wiring bugs are found before any
GPU time is spent.

## Before you trust a number

```bash
PYTHONPATH=. python -m pytest tests/ -q          # 120+ tests, under 2s
PYTHONPATH=. python scripts/verify_tokens.py     # phase 0 gate
PYTHONPATH=. python scripts/smoke_gpu.py         # GPU box only
```

Then check the sweep's own `control check:` line. It must say `match`.

## The VERIFY markers

`model.py` is the only file touching Qwen internals, and the module layout
moves between transformers releases. Lines marked `VERIFY` are assumptions
about attribute names and tensor shapes. Check each one against your
installed version before believing output. They are:

- `.visual`, `.model` (the decoder) and `.lm_head` on the top-level class
- `get_rope_index` living on the top-level class
- `config.video_token_id`
- qwen-vl-utils honouring `min_pixels` / `max_pixels` in the video message

`scripts/smoke_gpu.py` checks 3 and 4 are the test for all of them.

When one of these is wrong you get *plausible numbers*, not a crash. That
is the dangerous failure mode in this repo.

## Style

- numpy in the core so compression and position policies test without torch;
  convert at the model boundary only
- dataclasses for data, ABCs only where a second implementation already
  exists in the plan — four of them, and that is the budget
- no new dependencies without a line in the PR saying why
- comments explain *why*, never *what*

## Known open questions

Tracked properly in `specs/SPEC-003-position.md`. The short version:

- What temporal index should a merged slice carry? Unresolved. Run at least
  two policies and report the gap — this is the paper's silence, not ours.
- Slice similarity is the cosine of flattened token grids. Unchecked against
  Eq. 2-5 of the paper. If MARC pools frames first, change `_slice_vectors`.
- Sequential vs flat merge weighting (`CosineMerge(weighting=...)`): settle
  by running both.
