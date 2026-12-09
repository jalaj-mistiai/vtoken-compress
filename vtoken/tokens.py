"""Token counting for Qwen2.5-VL video input.

Phase 0. Everything downstream is a ratio of these numbers, so this module
is checked against the real AutoProcessor before anything else runs.

Pure functions, no classes -- there is only ever one implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

FACTOR = 28  # ViT patch 14 x spatial merge 2


@dataclass(frozen=True)
class VideoConfig:
    """Qwen owns the formula; these settings are the caller's choice.

    The defaults are MARC's: 1 fps, at most 64 frames, 128 patches per frame.
    Change max_patches and every token count below moves with it.
    """

    factor: int = FACTOR
    temporal_patch: int = 2        # 2 frames collapse into 1 temporal slice
    min_patches: int = 4           # floor, in 28x28 patches
    max_patches: int = 128         # cap, in 28x28 patches
    max_ratio: int = 200           # reject absurd aspect ratios
    fps: float = 1.0
    max_frames: int = 64

    @property
    def min_pixels(self) -> int:
        return self.min_patches * self.factor * self.factor

    @property
    def max_pixels(self) -> int:
        return self.max_patches * self.factor * self.factor


DEFAULT = VideoConfig()


def smart_resize(height: int, width: int, cfg: VideoConfig = DEFAULT) -> tuple[int, int]:
    """Snap a frame to the 28-pixel grid, respecting the pixel caps.

    Two traps live here:
      * step 1 ROUNDS, the rescale branches FLOOR (cap) and CEIL (floor).
      * the rescale branches read the RAW height/width, not the snapped ones.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"bad frame size {width}x{height}")
    if max(height, width) / min(height, width) > cfg.max_ratio:
        raise ValueError(
            f"aspect ratio {max(height, width) / min(height, width):.1f} "
            f"exceeds max_ratio {cfg.max_ratio}"
        )

    f = cfg.factor
    h_bar = max(f, round(height / f) * f)
    w_bar = max(f, round(width / f) * f)

    if h_bar * w_bar > cfg.max_pixels:
        beta = math.sqrt(height * width / cfg.max_pixels)
        h_bar = max(f, math.floor(height / beta / f) * f)
        w_bar = max(f, math.floor(width / beta / f) * f)
    elif h_bar * w_bar < cfg.min_pixels:
        beta = math.sqrt(cfg.min_pixels / (height * width))
        h_bar = math.ceil(height * beta / f) * f
        w_bar = math.ceil(width * beta / f) * f

    return h_bar, w_bar


def grid_shape(height: int, width: int, cfg: VideoConfig = DEFAULT) -> tuple[int, int]:
    """Post-resize frame expressed in 28x28 patches: (rows, cols)."""
    h_bar, w_bar = smart_resize(height, width, cfg)
    return h_bar // cfg.factor, w_bar // cfg.factor


def tokens_per_slice(height: int, width: int, cfg: VideoConfig = DEFAULT) -> int:
    """Visual tokens produced by one temporal slice (= temporal_patch frames)."""
    gh, gw = grid_shape(height, width, cfg)
    return gh * gw


def n_slices(n_frames: int, cfg: VideoConfig = DEFAULT) -> int:
    """Temporal slices for n_frames. An odd frame is padded, not dropped."""
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    return math.ceil(n_frames / cfg.temporal_patch)


def count_video_tokens(
    n_frames: int, height: int, width: int, cfg: VideoConfig = DEFAULT
) -> int:
    """Total visual tokens the LLM receives for a clip.

    MARC's headline 3,840 is this function at 64 frames of 16:9 video:
        ceil(64/2) * 120 = 32 * 120 = 3840
    """
    return n_slices(n_frames, cfg) * tokens_per_slice(height, width, cfg)


def frames_for_duration(seconds: float, cfg: VideoConfig = DEFAULT) -> int:
    """Frames sampled from a clip, before the max_frames cap bites."""
    return min(cfg.max_frames, max(1, int(seconds * cfg.fps)))


def describe(n_frames: int, height: int, width: int, cfg: VideoConfig = DEFAULT) -> str:
    """One line for logs and for the blog's worked example."""
    h_bar, w_bar = smart_resize(height, width, cfg)
    gh, gw = grid_shape(height, width, cfg)
    per = gh * gw
    sl = n_slices(n_frames, cfg)
    return (
        f"{width}x{height} -> {w_bar}x{h_bar} | grid {gh}x{gw} = {per} tok/slice | "
        f"{n_frames} frames -> {sl} slices | total {sl * per} tokens"
    )
