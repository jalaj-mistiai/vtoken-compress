# Specs

Behaviour is defined here before it is implemented. Each spec is small,
testable, and names the tests that prove it.

| spec | covers | status |
| --- | --- | --- |
| [SPEC-001](SPEC-001-tokens.md) | token counting, `smart_resize` | implemented |
| [SPEC-002](SPEC-002-compress.md) | compressors and merge plans | implemented |
| [SPEC-003](SPEC-003-position.md) | temporal position policies | **open question** |
| [SPEC-004](SPEC-004-measurement.md) | datasets, grading, the sweep | implemented |
| [SPEC-005](SPEC-005-model.md) | the Qwen wrapper | verified on GPU (smoke passed) |
| [SPEC-006](SPEC-006-benchmarks.md) | research benchmarks, multiple-choice grading | implemented; download unverified |

## Format

```
## Intent        one paragraph: what decision this enables
## Interface     the signatures
## Behaviour     numbered, each independently testable
## Acceptance    test names that prove each clause
## Open          what is not settled, and what would settle it
```

## Rules

- A clause that cannot be tested is not a clause. Rewrite it or drop it.
- Amending a spec is normal. Implementing something the spec does not say
  is not.
- `Open` sections are the honest part of this repo. Do not quietly close
  one by picking a default — close it with a measurement.
