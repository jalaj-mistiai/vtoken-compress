# SPEC-005 — The Qwen wrapper

> **Not covered by the CPU tests.** `scripts/smoke_gpu.py` is its test.

## Intent

Put the visual token stream under our control: run the vision tower, hand
the slices to a compressor, and run the language model over the result with
correct M-RoPE positions.

## What the first GPU run taught

Two silent failures, both producing plausible text:

- **`generate()` discards `position_ids`.** It rebuilds them itself, and
  with no video grid available it falls back to 1, 2, 3 numbering. The
  model then reads the video with no spatial or temporal coordinates. The
  clue was three different position policies producing identical output.
- **Hand-derived positions drift from the model's.** The real temporal step
  depends on the sampling fps and a model constant; it is not 1 per slice.

So: decoding is a hand-written greedy loop that calls the decoder directly,
and positions come from the model's own `get_rope_index`, never from a
reimplementation.

## Interface

```python
class VLM(ABC):
    def encode_video(self, sample) -> VisualTokens
    def answer(self, sample, tokens) -> Generation      # our pipeline
    def answer_stock(self, sample) -> Generation        # the model's own
```

## Behaviour

1. `encode_video` runs the vision tower once and reads each visual token's
   (t, h, w) from `get_rope_index`, stored relative to the visual span.
2. A mismatch between placeholder count, token count or slice count raises.
   No reshaping and hoping.
3. `answer` builds `[text | visual | text]` embeddings and positions. Text
   after the video continues from one past the largest visual position,
   which is the model's own rule.
4. Decoding is greedy: argmax, no sampling, no repetition penalty. The
   stock control uses the same rule.
5. The LM head is applied to the last position only. Applying it to the
   whole prefill builds a (sequence x 151,936) logits tensor, over a
   gigabyte, to read one row.
6. Prefill and decode are timed separately.
7. `StubVLM` implements the same interface with no torch and no download.
   It **simulates** the hypothesis and is never evidence.

## Acceptance (GPU, `scripts/smoke_gpu.py`)

| check | proves |
| --- | --- |
| 3 | at 1x our pipeline gives the same answer as stock `generate()` |
| 4 | changing the positions changes the model's scores, so they are live |
| 5 | 32 slices compress to 1 and the model still answers |
| 6 | prefill and decode times are both recorded |

## Open: the VERIFY markers

Assumptions about the installed transformers version. **A wrong one yields
plausible numbers, not an exception.**

| assumption | where |
| --- | --- |
| `.visual`, `.model`, `.lm_head` exist on the top-level class | `__init__` |
| `get_rope_index` lives on the top-level class | `encode_video` |
| `config.video_token_id` identifies the placeholders | `encode_video` |
| qwen-vl-utils honours `min_pixels` / `max_pixels` in the message | `_messages` |

Record the transformers and qwen-vl-utils versions in the post. Without
them the results are not reproducible.
