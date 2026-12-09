"""The VLM wrapper.

This is the riskiest file in the repo: it is the only one that reaches into
Qwen2.5-VL internals, and the module layout moves between transformers
releases. Pin the version and treat every line marked VERIFY as something
scripts/smoke_gpu.py must confirm before a single number is trusted.

Two lessons from the first GPU run are built into the design:

1. generate() cannot be used for the compressed path. It discards any
   position_ids it is given and rebuilds them, and with no video grid to
   go on it falls back to plain 1, 2, 3 numbering. The model then reads the
   video with no spatial or temporal coordinates and still produces
   plausible text. So decoding here is a hand-written greedy loop that
   calls the decoder directly, where our positions are honoured.

2. Positions are never re-derived by hand. encode_video asks the model's
   own get_rope_index for them and stores the visual part. At 1x our
   positions are therefore the model's positions by construction.

A side benefit of the manual loop: prefill and decode are timed
separately, which generate() cannot do.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .compress import Compressor, compress as do_compress
from .position import Compact, PositionPolicy
from .tokens import VideoConfig
from .types import QType, Sample, VisualTokens


@dataclass
class Generation:
    text: str
    n_visual_tokens: int
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    n_new_tokens: int = 0
    peak_vram_mb: float = 0.0
    first_logit: float = 0.0  # top logit of the first generated token


class VLM(ABC):
    """Two-stage interface: encode the video, then answer from tokens."""

    name: str = "base"
    is_stub: bool = False

    @abstractmethod
    def encode_video(self, sample: Sample) -> VisualTokens:
        """Run the vision tower only. Returns tokens before compression."""

    @abstractmethod
    def answer(self, sample: Sample, tokens: VisualTokens) -> Generation:
        """Run the LLM over (possibly compressed) visual tokens.

        Must be called after encode_video for the same sample.
        """

    @abstractmethod
    def answer_stock(self, sample: Sample) -> Generation:
        """The model's own untouched pipeline. The real control."""

    def run(
        self,
        sample: Sample,
        compressor: Compressor | None = None,
        target_slices: int | None = None,
        policy: PositionPolicy | None = None,
    ) -> tuple[Generation, int, int]:
        """encode -> compress -> answer. Returns (gen, n_in, n_out)."""
        tokens = self.encode_video(sample)
        n_in = tokens.n
        if compressor is not None and target_slices is not None:
            tokens = do_compress(tokens, compressor, target_slices, policy or Compact())
        return self.answer(sample, tokens), n_in, tokens.n


# --------------------------------------------------------------------------
# stub -- runs anywhere, no GPU, no download
# --------------------------------------------------------------------------


class StubVLM(VLM):
    """Deterministic fake for wiring tests and dry runs.

    It SIMULATES the hypothesis rather than testing it: temporal answers
    degrade with compression, object answers do not. Useful for checking
    the harness and the plotting end to end, worthless as evidence.

    The sweep stamps `stub:` on every row it produces, so stub output can
    never be mistaken for a result.
    """

    name = "stub"
    is_stub = True

    def __init__(
        self, n_slices: int = 32, rows: int = 10, cols: int = 12,
        d: int = 16, t_step: int = 4, seed: int = 0,
    ) -> None:
        self.n_slices = n_slices
        self.rows, self.cols = rows, cols
        self.d = d
        self.t_step = t_step
        self.seed = seed

    def encode_video(self, sample: Sample) -> VisualTokens:
        rs = np.random.RandomState(_stable_seed(sample.sample_id, self.seed))
        t, s = self.n_slices, self.rows * self.cols
        scene = rs.randn(1, s, self.d)                      # static layout
        drift = np.cumsum(rs.randn(t, 1, self.d) * 0.3, 0)  # slow change in time
        emb = (scene + drift + rs.randn(t, s, self.d) * 0.05).astype(np.float32)
        return VisualTokens(
            embeddings=emb.reshape(t * s, self.d),
            t_index=np.repeat(np.arange(t) * self.t_step, s),
            h_index=np.tile(np.repeat(np.arange(self.rows), self.cols), t),
            w_index=np.tile(np.arange(self.cols), t * self.rows),
            slice_len=s,
        )

    def answer(self, sample: Sample, tokens: VisualTokens) -> Generation:
        kept = tokens.n_slices / max(self.n_slices, 1)
        rs = np.random.RandomState(_stable_seed(sample.sample_id, self.seed + 1))

        # simulated: temporal questions need the timeline, objects do not
        floor = {
            QType.OBJECT: 0.92,
            QType.SPATIAL: 0.80,
            QType.COUNT: 0.70,
            QType.TEMPORAL: 0.25,
        }[sample.qtype]
        right = rs.rand() < floor + (0.95 - floor) * kept

        return Generation(
            text=sample.answer if right else _wrong_answer(sample, rs),
            n_visual_tokens=tokens.n,
            prefill_ms=0.02 * tokens.n,
            decode_ms=40.0,
            n_new_tokens=4,
        )

    def answer_stock(self, sample: Sample) -> Generation:
        return self.answer(sample, self.encode_video(sample))


def _wrong_answer(sample: Sample, rs: np.random.RandomState) -> str:
    options = sample.meta.get("options") if isinstance(sample.meta, dict) else None
    if options:
        others = sorted(k for k in options if k != sample.answer.strip()[:1].upper())
        if others:
            return str(rs.choice(others))
    low = sample.answer.strip().lower()
    if low in {"yes", "no"}:
        return "no" if low == "yes" else "yes"
    if low.isdigit():
        return str(max(0, int(low) + int(rs.choice([-2, -1, 1, 2]))))
    return "unknown"


def _stable_seed(text: str, salt: int) -> int:
    h = hashlib.sha256(f"{salt}:{text}".encode()).hexdigest()
    return int(h[:8], 16)


# --------------------------------------------------------------------------
# the real thing
# --------------------------------------------------------------------------


class QwenVLM(VLM):
    """Qwen2.5-VL (or any fine-tune of it) with the visual tokens under our
    control.

    Decoding is plain greedy: argmax, no sampling, no repetition penalty.
    State that in the write-up.

    Requires torch, transformers, qwen-vl-utils and a video decoder
    (decord). Nothing here is exercised by the CPU test suite.
    """

    name = "qwen2.5-vl"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        cfg: VideoConfig | None = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 32,
        repetition_penalty: float = 1.0,
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self._torch = torch
        self.cfg = cfg or VideoConfig()
        self.max_new_tokens = max_new_tokens
        # One setting for BOTH paths. The 1x control only holds if our hand
        # written loop and generate() decode by the same rules, so this must
        # never be set on one side alone.
        self.repetition_penalty = repetition_penalty

        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=self.cfg.min_pixels, max_pixels=self.cfg.max_pixels
        )
        # versions differ on whether the kwargs reach the video path
        self.processor.image_processor.min_pixels = self.cfg.min_pixels
        self.processor.image_processor.max_pixels = self.cfg.max_pixels

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=getattr(torch, dtype), device_map=device
        ).eval()

        # VERIFY: attribute names. 4.49-4.51 expose .visual, .model (the
        # decoder) and .lm_head on the top-level class.
        self.visual = getattr(self.model, "visual", None)
        self.decoder = getattr(self.model, "model", None)
        self.lm_head = getattr(self.model, "lm_head", None)
        for attr in ("visual", "decoder", "lm_head"):
            if getattr(self, attr) is None:
                raise AttributeError(
                    f"could not find the model's {attr}. The module layout "
                    "differs in this transformers version; update QwenVLM.__init__."
                )
        if not hasattr(self.model, "get_rope_index"):
            raise AttributeError(
                "model has no get_rope_index. In newer transformers it moved; "
                "update QwenVLM.encode_video to call it where it now lives."
            )

        eos = self.model.generation_config.eos_token_id
        self._eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self._ctx: dict | None = None

    # -- stage 1 ------------------------------------------------------------

    def encode_video(self, sample: Sample) -> VisualTokens:
        torch = self._torch
        inputs = self._prepare(self._messages(sample))
        dev = self.model.device

        input_ids = inputs["input_ids"].to(dev)
        grid = inputs["video_grid_thw"].to(dev)

        with torch.no_grad():
            embeds = self.visual(
                inputs["pixel_values_videos"].to(dev, self.model.dtype),
                grid_thw=grid,
            )
            # The model's own positions, for the uncompressed sequence.
            spg = inputs.get("second_per_grid_ts")
            if hasattr(spg, "to"):
                spg = spg.to(dev)
            pos, _ = self.model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=None,
                video_grid_thw=grid,
                second_per_grid_ts=spg,
                attention_mask=inputs["attention_mask"].to(dev),
            )  # (3, 1, seq)

        mask = input_ids[0] == self.model.config.video_token_id  # VERIFY
        where = mask.nonzero().flatten()
        n = int(embeds.shape[0])
        if where.numel() != n:
            raise ValueError(
                f"{where.numel()} video placeholders but the vision tower "
                f"returned {n} tokens"
            )
        first, last = int(where[0]), int(where[-1])
        if last - first + 1 != n:
            raise ValueError("video placeholders are not one contiguous span")

        vis = pos[:, 0, first:last + 1]
        base = int(vis.min())
        rel = (vis - base).cpu().numpy()

        n_slices = int(grid[0, 0])
        if n % n_slices != 0:
            raise ValueError(f"{n} tokens do not divide into {n_slices} slices")

        self._ctx = {
            "sample_id": sample.sample_id,
            "input_ids": input_ids[0],
            "first": first,
            "last": last,
            "base": base,
            "pos_before": pos[:, :, :first],
        }
        return VisualTokens(
            embeddings=embeds.float().cpu().numpy(),
            t_index=rel[0],
            h_index=rel[1],
            w_index=rel[2],
            slice_len=n // n_slices,
        )

    # -- stage 2 ------------------------------------------------------------

    def answer(self, sample: Sample, tokens: VisualTokens,
               repetition_penalty: float | None = None) -> Generation:
        torch = self._torch
        ctx = self._ctx
        if ctx is None or ctx["sample_id"] != sample.sample_id:
            raise RuntimeError("call encode_video() for this sample before answer()")

        inputs_embeds, position_ids = self._build_inputs(ctx, tokens)
        return self._greedy(
            inputs_embeds, position_ids, tokens.n,
            prompt_ids=ctx["input_ids"],
            repetition_penalty=(self.repetition_penalty if repetition_penalty is None
                                else repetition_penalty),
        )

    def probe(self, sample: Sample, tokens: VisualTokens) -> np.ndarray:
        """Final-position hidden state after prefill, as float32.

        A fingerprint of everything the model computed from this input.
        smoke_gpu.py compares fingerprints to prove that changing the
        position ids changes the computation. One output logit is too
        coarse for that: in bfloat16 a logit near 30 moves in steps of
        0.125, so a real but small effect rounds away to exactly nothing.
        """
        torch = self._torch
        ctx = self._ctx
        if ctx is None or ctx["sample_id"] != sample.sample_id:
            raise RuntimeError("call encode_video() for this sample before probe()")
        inputs_embeds, position_ids = self._build_inputs(ctx, tokens)
        with torch.no_grad():
            out = self.decoder(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            )
        return out.last_hidden_state[0, -1].float().cpu().numpy()

    def _build_inputs(self, ctx: dict, tokens: VisualTokens):
        """[text | visual | text] embeddings and their positions."""
        torch = self._torch
        dev = self.model.device
        ids = ctx["input_ids"]
        emb = self.model.get_input_embeddings()

        with torch.no_grad():
            pre = emb(ids[: ctx["first"]])
            post = emb(ids[ctx["last"] + 1:])
            vis = torch.from_numpy(tokens.embeddings).to(dev, self.model.dtype)
            inputs_embeds = torch.cat([pre, vis, post], dim=0).unsqueeze(0)

        position_ids = self._positions(ctx, tokens, n_after=int(post.shape[0]))
        return inputs_embeds, position_ids

    def answer_stock(self, sample: Sample,
                     repetition_penalty: float | None = None) -> Generation:
        """generate() on untouched inputs, with the same decoding rule.

        repetition_penalty=1.0 matches the harness's plain greedy loop.
        Pass the model's own default (generation_config.json) to measure
        how much that one setting changes a benchmark score.
        """
        torch = self._torch
        from .metrics import peak_vram_mb, reset_peak_memory, timer

        if repetition_penalty is None:
            repetition_penalty = self.repetition_penalty
        inputs = self._prepare(self._messages(sample)).to(self.model.device)
        reset_peak_memory()
        with torch.no_grad(), timer() as ms:
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=repetition_penalty,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        new = out[0, inputs["input_ids"].shape[1]:]
        text = self.processor.tokenizer.decode(new, skip_special_tokens=True).strip()
        n_vis = int((inputs["input_ids"][0] == self.model.config.video_token_id).sum())
        return Generation(
            text=text,
            n_visual_tokens=n_vis,
            prefill_ms=ms[0],  # total; generate() cannot split the phases
            n_new_tokens=int(new.shape[0]),
            peak_vram_mb=peak_vram_mb(),
        )

    # -- helpers -------------------------------------------------------------

    def _positions(self, ctx: dict, tokens: VisualTokens, n_after: int):
        """(3, 1, seq) M-RoPE positions for [text | visual | text].

        Text before the video keeps the model's own positions. Visual
        tokens use their (t, h, w) plus the span offset. Text after the
        video continues from one past the largest visual position, which
        is the model's own rule.
        """
        torch = self._torch
        dev = self.model.device
        vis = torch.from_numpy(
            np.stack([tokens.t_index, tokens.h_index, tokens.w_index]).astype(np.int64)
        ).to(dev) + ctx["base"]
        start = int(vis.max()) + 1
        after = torch.arange(start, start + n_after, device=dev).expand(3, -1)
        pos = torch.cat([ctx["pos_before"][:, 0, :], vis, after], dim=1)
        return pos.unsqueeze(1)

    def _greedy(self, inputs_embeds, position_ids, n_visual: int,
                prompt_ids=None, repetition_penalty: float = 1.0) -> Generation:
        """Prefill once, then decode token by token against the KV cache.

        The repetition penalty is applied here, over the prompt plus what
        has been generated, exactly as generate() would. Without it this
        loop and the stock control decode by different rules.
        """
        torch = self._torch
        from .decoding import apply_repetition_penalty
        from .metrics import peak_vram_mb, reset_peak_memory, timer

        emb = self.model.get_input_embeddings()
        dev = self.model.device
        reset_peak_memory()
        # The visual placeholder id sits in here and is never generated, so
        # penalising it changes nothing; keeping it matches generate().
        seen = set() if prompt_ids is None else {int(t) for t in prompt_ids}

        with torch.no_grad():
            with timer() as prefill_ms:
                logits, past = self._step(inputs_embeds, position_ids, None)
                tok = apply_repetition_penalty(logits, seen, repetition_penalty).argmax()
            first_logit = float(logits.max())

            next_pos = int(position_ids.max()) + 1
            new_ids: list[int] = []
            with timer() as decode_ms:
                for _ in range(self.max_new_tokens):
                    tid = int(tok)
                    if tid in self._eos:
                        break
                    new_ids.append(tid)
                    seen.add(tid)
                    step_pos = torch.full((3, 1, 1), next_pos, dtype=torch.long, device=dev)
                    logits, past = self._step(emb(tok.view(1, 1)), step_pos, past)
                    tok = apply_repetition_penalty(logits, seen, repetition_penalty).argmax()
                    next_pos += 1

        text = self.processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return Generation(
            text=text,
            n_visual_tokens=n_visual,
            prefill_ms=prefill_ms[0],
            decode_ms=decode_ms[0],
            n_new_tokens=len(new_ids),
            peak_vram_mb=peak_vram_mb(),
            first_logit=first_logit,
        )

    def _step(self, inputs_embeds, position_ids, past):
        """One decoder call. Returns (logits of the last position, cache).

        The LM head is applied to the LAST position only. Applying it to
        the whole prefill would build a (seq x 151,936) logits tensor, over
        a gigabyte at 3,500 tokens, to read one row of it.
        """
        out = self.decoder(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        logits = self.lm_head(out.last_hidden_state[:, -1:, :])[0, -1]
        return logits, out.past_key_values

    def _messages(self, sample: Sample) -> list[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": str(sample.video_path),
                        "fps": self.cfg.fps,
                        "max_frames": self.cfg.max_frames,
                        # Give qwen-vl-utils OUR caps. Left to its defaults it
                        # resizes frames with its own limits first, and the
                        # processor then resizes again from that intermediate
                        # size, which changes the token count.
                        "min_pixels": self.cfg.min_pixels,
                        "max_pixels": self.cfg.max_pixels,
                    },
                    {"type": "text", "text": sample.question},
                ],
            }
        ]

    def _prepare(self, messages: list[dict]):
        from qwen_vl_utils import process_vision_info

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        try:
            images, videos, video_kwargs = process_vision_info(
                messages, return_video_kwargs=True
            )
        except TypeError:  # older qwen-vl-utils
            images, videos = process_vision_info(messages)
            video_kwargs = {}
        # video_kwargs carries the real sampling fps, which sets the temporal
        # spacing of the position ids. Newer qwen-vl-utils adds other keys
        # this processor version does not accept.
        video_kwargs = {k: v for k, v in video_kwargs.items() if k == "fps"}
        return self.processor(
            text=[text], images=images, videos=videos,
            padding=True, return_tensors="pt", **video_kwargs,
        )


REGISTRY: dict[str, type[VLM]] = {StubVLM.name: StubVLM, QwenVLM.name: QwenVLM}
