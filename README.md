# vtoken-compress

Measuring what visual-token compression actually costs on video question answering.

**Headline result.** Compressing a clip from ~670 visual tokens to 120 with a training-free
merge costs **9.7 accuracy points** on TempCompass (Qwen2.5-VL-3B, 1,580 questions). The
average hides the shape of the damage:

| category | uncompressed | one slice | change (95% CI) |
|---|---:|---:|---|
| action | 95.6 | 90.6 | −4.9 [−7.7, −2.4] |
| attribute change | 63.5 | 44.7 | −18.9 [−23.6, −14.2] |
| direction | 37.9 | 35.1 | −2.8 [−5.5, +0.1] |
| **order** | 62.9 | 40.2 | **−22.7 [−28.5, −17.2]** |
| speed | 51.4 | 50.1 | −1.4 [−4.4, +1.8] |
| all | 62.4 | 52.7 | −9.7 [−11.6, −8.0] |

Merging preserves what a scene looks like and destroys when things happened.

## Three findings you only get from the controls

**1. A blind baseline changes the reading.** Asked the same questions with *no video*, the
model scores 40.4. So `direction` at 37.9 was never using the video at all — it looked
"robust to compression" because there was nothing there to lose. Of what the video does
contribute, `order` keeps 18% after compression and `action` keeps 89%.

**2. Merging does not beat dropping frames.** Paired across questions, the interval contains
zero at every ratio. 52.7 vs 52.9 at one slice.

**3. The scorer can reverse the sign of the result.** The same checkpoint on the same
questions scores anywhere from 14.5 to 62.4 depending on the prompt, how the answer is read,
and one decoding flag. Under a strict tags-only scorer, compression appears to *improve*
accuracy with no training — because it raises format compliance from 59% to 82%.

## Method

Qwen2.5-VL-3B at the MARC paper's settings ([arXiv 2510.07915](https://arxiv.org/abs/2510.07915)):
1 fps, ≤64 frames, ≤128×28×28 px per frame, greedy decoding. Compression is the paper's
training-free merge — repeatedly average the two most similar neighbouring frames — with no
retrieval stage and no training stage. This measures the compression step alone, not anyone's
published system.

**The control is the model's own pipeline.** Every question is answered twice at 1×: once
through an untouched `generate()`, once through this harness with nothing compressed. They
matched word for word on 1,580 of 1,580 questions. Mean visual tokens, 672.6 uncompressed and
120.0 compressed, match the paper's reported 668.84 and 120.

## Layout

| file | what it does |
|---|---|
| `vtoken/tokens.py` | `smart_resize`, token counting — the x-axis |
| `vtoken/compress.py` | the merge (paper Eq. 2–5), plus drop and uniform baselines |
| `vtoken/position.py` | what timestamp a merged slice claims — **the paper is silent** |
| `vtoken/model.py` | the Qwen wrapper, and a GPU-free stub |
| `vtoken/decoding.py` | sampling rules shared by the hand-written loop and the control |
| `vtoken/benchmarks.py` | research benchmarks converted to one manifest format |
| `vtoken/grade.py` | programmatic graders, no model judges |
| `vtoken/sweep.py` | the grid → `results.csv` |

`generate()` is **not** used for the compressed path: it discards the position ids it is given
and renumbers the sequence, so the model reads the video with no coordinates and still answers
plausibly. Decoding here is a hand-written greedy loop where positions are honoured, which also
lets prefill and decode be timed separately.

## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=. python -m pytest tests/ -q              # 132 tests, ~2s, no GPU

python scripts/verify_tokens.py                      # token counts vs the real processor
python scripts/smoke_gpu.py --video clip.mp4         # 8 gates; run this first

python scripts/fetch_tempcompass.py --root ~/data/tempcompass
python scripts/run_sweep.py --model qwen \
    --data ~/data/tempcompass/tempcompass_mc.jsonl \
    --video-root ~/data/tempcompass/videos \
    --policies compact first_frame mean_time \
    --out results/tempcompass_full_fps1.csv
python scripts/analyze_results.py --csv results/tempcompass_full_fps1.csv \
    --manifest ~/data/tempcompass/tempcompass_mc.jsonl
```

Controls and side experiments:

```bash
python scripts/run_blind.py --data ... --sweep ...        # the no-video floor
python scripts/run_paper_prompt.py --data ... --out ...   # the paper's own prompt
python scripts/minimal_splice.py --video clip.mp4 --keep 1  # the whole trick, one file
```

`results.csv` keeps every raw model answer next to every verdict, so any grading decision can
be revisited without re-running the GPU.

## Limits

One model (3B), one benchmark, one of its four task formats. TempCompass clips are short — a
median of 5 temporal slices — so the real maximum compression here is about 5.6×, not 32×.
Intervals are bootstrap intervals over questions, from a single run per configuration.

## Write-up

A six-part series walks through the token arithmetic, where the time and memory go, the method,
how the splice is done, and these results.

## Credit

The method is MARC's (University of Bristol + Memories.ai Research, ICLR 2026). This is an
independent implementation and measurement, not the authors' code, and any error here is mine.

## Licence

MIT.
