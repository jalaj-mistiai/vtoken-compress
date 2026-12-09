"""Phase 0 gate.

These are the numbers the formula must produce. They are checked against
the real AutoProcessor by scripts/verify_tokens.py -- these tests only
pin the formula so a refactor cannot silently move it.
"""

import math

import pytest

from vtoken.tokens import (
    VideoConfig,
    count_video_tokens,
    grid_shape,
    n_slices,
    smart_resize,
    tokens_per_slice,
)

CFG = VideoConfig()


# --- the five aspect-ratio cases -------------------------------------------


@pytest.mark.parametrize(
    "label,height,width,expected",
    [
        ("16:9 1080p", 1080, 1920, 120),
        ("4:3", 1080, 1440, 117),   # the floor loses most of a row
        ("square", 1000, 1000, 121),
        ("ultrawide", 1080, 2560, 119),
    ],
)
def test_tokens_per_slice(label, height, width, expected):
    assert tokens_per_slice(height, width, CFG) == expected, label


def test_nothing_reaches_the_cap():
    """128 patches is the budget; aspect ratio decides how much is wasted."""
    for h, w in [(1080, 1920), (1080, 1440), (1000, 1000), (1080, 2560)]:
        assert tokens_per_slice(h, w, CFG) <= CFG.max_patches


def test_small_frame_uses_the_ceil_branch():
    """Below min_pixels the resize grows the frame, using ceil not floor."""
    h_bar, w_bar = smart_resize(60, 80, CFG)
    assert h_bar * w_bar >= CFG.min_pixels
    assert h_bar % CFG.factor == 0 and w_bar % CFG.factor == 0


def test_resize_always_lands_on_the_grid():
    for h in (37, 100, 480, 1080, 2160):
        for w in (53, 100, 640, 1920, 3840):
            h_bar, w_bar = smart_resize(h, w, CFG)
            assert h_bar % CFG.factor == 0
            assert w_bar % CFG.factor == 0
            assert h_bar >= CFG.factor and w_bar >= CFG.factor


def test_absurd_ratio_is_rejected():
    with pytest.raises(ValueError):
        smart_resize(1, 500, CFG)


# --- temporal ---------------------------------------------------------------


@pytest.mark.parametrize(
    "frames,expected", [(1, 1), (2, 1), (3, 2), (63, 32), (64, 32)]
)
def test_odd_frames_are_padded_not_dropped(frames, expected):
    assert n_slices(frames, CFG) == expected


def test_marcs_headline_number():
    """64 frames of 16:9 at 128 patches/frame is the paper's 3,840."""
    assert count_video_tokens(64, 1080, 1920, CFG) == 3840


def test_compression_target_is_one_slice():
    """MARC's ~120 target is exactly one 16:9 slice."""
    assert tokens_per_slice(1080, 1920, CFG) == 120
    assert count_video_tokens(64, 1080, 1920, CFG) / 120 == 32


# --- the cap is a setting, not a law ---------------------------------------


def test_changing_the_cap_moves_everything():
    small = VideoConfig(max_patches=64)
    assert tokens_per_slice(1080, 1920, small) < tokens_per_slice(1080, 1920, CFG)
    assert count_video_tokens(64, 1080, 1920, small) < 3840


def test_frame_size_barely_matters_once_capped():
    """720p and 1080p 16:9 both hit the cap, so both give the same count."""
    assert tokens_per_slice(720, 1280, CFG) == tokens_per_slice(1080, 1920, CFG)
