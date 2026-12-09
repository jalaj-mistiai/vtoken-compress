#!/usr/bin/env python3
"""The whole trick in one file. Read it top to bottom.

    python scripts/minimal_splice.py --video clip.mp4 --keep 1

Qwen2.5-VL is two machines joined at one point: a vision tower that turns
frames into tokens, and a language model that reads them. generate() runs
both and never lets you touch what passes between. This script runs the
two halves by hand and edits the tokens in the middle.

No classes, no similarity test, no options: slices are merged in equal
runs. The real harness (vtoken/model.py, vtoken/compress.py) does the same
eight steps with more care.
"""

import argparse
import os

os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--question", default="Is there a person in this video?")
ap.add_argument("--keep", type=int, default=1, help="slices to keep after merging")
args = ap.parse_args()

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MIN_PIXELS = 4 * 28 * 28      # MARC's cap: at most 128 tokens per frame
MAX_PIXELS = 128 * 28 * 28

# STEP 0: load the model and name its three parts
processor = AutoProcessor.from_pretrained(
    MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
)
processor.image_processor.min_pixels = MIN_PIXELS
processor.image_processor.max_pixels = MAX_PIXELS
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda"
).eval()
dev = model.device

vision_tower = model.visual                  # frames -> visual tokens
language_model = model.model                 # tokens -> hidden states
to_vocabulary = model.lm_head                # hidden state -> a score per word
embed_text = model.get_input_embeddings()    # token id -> vector

# STEP 1: build the normal inputs, exactly what generate() would receive
messages = [{
    "role": "user",
    "content": [
        {"type": "video", "video": args.video, "fps": 1.0, "max_frames": 64,
         "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
        {"type": "text", "text": args.question},
    ],
}]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
try:
    images, videos, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
except TypeError:
    images, videos = process_vision_info(messages)
    video_kwargs = {}
video_kwargs = {k: v for k, v in video_kwargs.items() if k == "fps"}
inputs = processor(
    text=[prompt], images=images, videos=videos,
    padding=True, return_tensors="pt", **video_kwargs,
).to(dev)

input_ids = inputs["input_ids"]          # (1, sequence length)
grid = inputs["video_grid_thw"]          # [[slices, patch rows, patch cols]]
print(f"1. prompt is {input_ids.shape[1]} tokens long, grid = {grid[0].tolist()}")

# STEP 2: run ONLY the vision tower, and stop
with torch.no_grad():
    visual = vision_tower(
        inputs["pixel_values_videos"].to(dev, model.dtype), grid_thw=grid
    )                                    # (visual tokens, 2048)
T = int(grid[0, 0])                      # number of slices
S = visual.shape[0] // T                 # tokens in one slice
print(f"2. vision tower gave {visual.shape[0]} tokens = {T} slices x {S}")

# STEP 3: ask the model where every token sits (time, row, column)
seconds = inputs.get("second_per_grid_ts")
if hasattr(seconds, "to"):
    seconds = seconds.to(dev)
with torch.no_grad():
    positions, _ = model.get_rope_index(
        input_ids=input_ids, image_grid_thw=None, video_grid_thw=grid,
        second_per_grid_ts=seconds, attention_mask=inputs["attention_mask"],
    )                                    # (3, 1, sequence length)
slots = (input_ids[0] == model.config.video_token_id).nonzero().flatten()
first, last = int(slots[0]), int(slots[-1])
assert last - first + 1 == visual.shape[0], "placeholders and tokens disagree"
visual_pos = positions[:, 0, first:last + 1].reshape(3, T, S)
print(f"3. the video sits in slots {first}..{last}; "
      f"slice times = {visual_pos[0, :, 0].tolist()[:5]} ...")


# STEP 4: compress. Average equal runs of slices, position by position
def compress(keep):
    keep = max(1, min(keep, T))
    slices = visual.float().reshape(T, S, -1)
    runs = torch.arange(T, device=dev).tensor_split(keep)
    small = torch.stack([slices[run].mean(dim=0) for run in runs])    # (keep, S, 2048)
    small_pos = visual_pos[:, :keep, :]      # timestamps of the first `keep` slices
    return small.reshape(keep * S, -1).to(model.dtype), small_pos.reshape(3, keep * S)


# STEP 5: splice. [text before | our visual tokens | text after]
def splice(small, small_pos):
    before = embed_text(input_ids[0, :first])
    after = embed_text(input_ids[0, last + 1:])
    sequence = torch.cat([before, small, after]).unsqueeze(0)

    start = int(small_pos.max()) + 1         # text resumes one past the video
    after_pos = torch.arange(start, start + after.shape[0], device=dev).expand(3, -1)
    pos = torch.cat([positions[:, 0, :first], small_pos, after_pos], dim=1)
    return sequence, pos.unsqueeze(1)


# STEP 6: run ONLY the language model. Prefill once, then word by word
def one_call(vectors, pos, cache):
    out = language_model(
        inputs_embeds=vectors, position_ids=pos,
        past_key_values=cache, use_cache=True, return_dict=True,
    )
    scores = to_vocabulary(out.last_hidden_state[:, -1:, :])[0, -1]
    return scores, out.past_key_values


def answer(sequence, pos, max_new_tokens=32):
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, (list, tuple)) else [stop])
    words = []
    with torch.no_grad():
        scores, cache = one_call(sequence, pos, None)            # prefill
        token = scores.argmax()
        next_pos = int(pos.max()) + 1
        for _ in range(max_new_tokens):                          # decode
            if int(token) in stop:
                break
            words.append(int(token))
            here = torch.full((3, 1, 1), next_pos, dtype=torch.long, device=dev)
            scores, cache = one_call(embed_text(token.view(1, 1)), here, cache)
            token = scores.argmax()
            next_pos += 1
    return processor.tokenizer.decode(words, skip_special_tokens=True).strip()


# STEP 7: the check. Run it three ways and compare
with torch.no_grad():
    out = model.generate(
        **inputs, max_new_tokens=32, do_sample=False, repetition_penalty=1.0,
        temperature=None, top_p=None, top_k=None,
    )
stock = processor.tokenizer.decode(
    out[0, input_ids.shape[1]:], skip_special_tokens=True
).strip()

by_hand = answer(*splice(*compress(T)))             # nothing merged
keep = max(1, min(args.keep, T))
squeezed = answer(*splice(*compress(keep)))         # merged

print()
print(f"A. generate(), untouched        {T * S:>5} tokens: {stock!r}")
print(f"B. by hand, nothing merged      {T * S:>5} tokens: {by_hand!r}")
print(f"C. by hand, {T} slices -> {keep:<2}       {keep * S:>5} tokens: {squeezed!r}")
print()
print("A and B match: the hand-built pipeline is faithful." if stock == by_hand
      else "A and B DIFFER: the hand-built pipeline is wrong somewhere.")
