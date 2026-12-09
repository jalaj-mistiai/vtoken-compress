"""Compressor and position-policy behaviour.

Compression works on whole temporal slices. These tests pin that, the
order dependence of sequential merging, and the property the 1x control
rests on: with nothing merged, every policy returns the model's own
positions and the embeddings pass through bit for bit.
"""

import time

import numpy as np
import pytest

from vtoken.compress import (
    CosineMerge,
    Identity,
    UniformDrop,
    UniformMerge,
    apply_plan,
    compress,
)
from vtoken.position import Compact, FirstFrame, MeanTime
from vtoken.types import MergePlan, VisualTokens

T_STEP = 4  # the model's native temporal spacing in these tests


def make_tokens(slices: np.ndarray, rows: int | None = None, t=None) -> VisualTokens:
    """slices is (T, S, d). Builds a clip of T slices of S tokens."""
    t_n, s, d = slices.shape
    rows = rows or 1
    cols = s // rows
    slice_t = np.asarray(t) if t is not None else np.arange(t_n) * T_STEP
    return VisualTokens(
        embeddings=slices.reshape(t_n * s, d).astype(np.float32),
        t_index=np.repeat(slice_t, s),
        h_index=np.tile(np.repeat(np.arange(rows), cols), t_n),
        w_index=np.tile(np.arange(cols), t_n * rows),
        slice_len=s,
    )


def rand_tokens(t_n=16, s=6, d=5, seed=0, rows=2) -> VisualTokens:
    return make_tokens(np.random.RandomState(seed).randn(t_n, s, d), rows=rows)


ALL = (CosineMerge(), UniformMerge(), UniformDrop(), Identity())


# --- the order-dependence finding -------------------------------------------


def test_sequential_merge_weights_sources_unequally():
    """Four one-hot slices merged to one read out the merge weights.

    Every adjacent similarity is 0, so every comparison ties and the
    leftmost pair always wins. Each merge averages the two CURRENT slices,
    so earlier ones get halved again and again:

        (s0, s1)     -> [.5,   .5,   0,   0 ]
        (that, s2)   -> [.25,  .25,  .5,  0 ]
        (that, s3)   -> [.125, .125, .25, .5]

    Later frames dominate. Reverse the clip and the answer changes.
    """
    tokens = make_tokens(np.eye(4).reshape(4, 1, 4))
    plan = CosineMerge().plan(tokens, target_slices=1)

    assert plan.groups == [[0, 1, 2, 3]]
    np.testing.assert_allclose(plan.weights[0], [0.125, 0.125, 0.25, 0.5])

    out = apply_plan(tokens, plan)
    np.testing.assert_allclose(out.embeddings[0], [0.125, 0.125, 0.25, 0.5])


def test_flat_weighting_counts_every_slice_equally():
    tokens = make_tokens(np.eye(4).reshape(4, 1, 4))
    out = compress(tokens, CosineMerge(weighting="flat"), 1)
    np.testing.assert_allclose(out.embeddings[0], [0.25, 0.25, 0.25, 0.25])


def test_unknown_weighting_is_rejected():
    with pytest.raises(ValueError):
        CosineMerge(weighting="clever")


# --- following the paper ----------------------------------------------------


def test_similarity_is_patch_aligned_not_flattened():
    """MARC Eq. 3. One bright patch must not dominate the comparison.

    Patch 0 matches perfectly, patch 1 is orthogonal: the answer is 0.5.
    The cosine of the flattened grids would say ~1.0, because the bright
    patch swamps the dim one.
    """
    from vtoken.compress import patch_similarity

    a = np.array([[10.0, 0.0], [0.0, 0.1]])
    b = np.array([[10.0, 0.0], [0.1, 0.0]])
    assert abs(patch_similarity(a, b) - 0.5) < 1e-6
    flat = float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert flat > 0.99


def test_windowed_merge_keeps_every_stretch_of_the_clip():
    """With windows, no window can be swallowed by a neighbour while the
    budget still allows one slice each."""
    from vtoken.compress import WindowedCosineMerge

    tokens = rand_tokens(t_n=16, seed=9)
    plan = WindowedCosineMerge().plan(tokens, 4)  # window of 4, keep 4
    assert plan.groups == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]


def test_windowed_merge_crosses_windows_only_when_it_must():
    from vtoken.compress import WindowedCosineMerge

    tokens = rand_tokens(t_n=16, seed=9)
    for target in (1, 2, 3, 5, 8, 12):
        plan = WindowedCosineMerge().plan(tokens, target)
        plan.validate(16)
        assert plan.n_out == target
        for g in plan.groups:
            assert g == list(range(g[0], g[-1] + 1))


def test_unwindowed_merge_can_swallow_a_static_stretch():
    """Why windows exist: a still scene followed by action. Global merging
    spends the whole budget on the action and folds the still part away."""
    still = np.ones((12, 3, 4))
    action = np.random.RandomState(1).randn(4, 3, 4)
    tokens = make_tokens(np.concatenate([still, action]))
    plan = CosineMerge().plan(tokens, 4)
    assert max(len(g) for g in plan.groups) >= 12


# --- compression acts on slices, never inside one ---------------------------


@pytest.mark.parametrize("target", [1, 2, 5, 8])
def test_output_is_whole_slices_on_the_original_grid(target):
    tokens = rand_tokens(t_n=16, s=6, rows=2)
    for comp in (CosineMerge(), UniformMerge(), UniformDrop()):
        out = compress(tokens, comp, target)
        assert out.slice_len == tokens.slice_len, comp.name
        assert out.n_slices == target, comp.name
        assert out.n == target * tokens.slice_len, comp.name
        # every output slice carries the untouched spatial coordinates
        s = tokens.slice_len
        for i in range(out.n_slices):
            np.testing.assert_array_equal(out.h_index[i * s:(i + 1) * s], tokens.h_index[:s])
            np.testing.assert_array_equal(out.w_index[i * s:(i + 1) * s], tokens.w_index[:s])


def test_merge_is_position_wise():
    """Token (row, col) of the result mixes only tokens at (row, col)."""
    a = np.zeros((1, 3, 2)); a[0, :, 0] = [1, 2, 3]
    b = np.zeros((1, 3, 2)); b[0, :, 0] = [10, 20, 30]
    tokens = make_tokens(np.concatenate([a, b]))
    out = compress(tokens, UniformMerge(), 1)
    np.testing.assert_allclose(out.embeddings[:, 0], [5.5, 11.0, 16.5])


# --- the 1x control ---------------------------------------------------------


def test_identity_is_bit_for_bit():
    tokens = rand_tokens()
    for policy in (Compact(), FirstFrame(), MeanTime()):
        out = compress(tokens, Identity(), tokens.n_slices, policy)
        assert np.array_equal(out.embeddings, tokens.embeddings), policy.name
        np.testing.assert_array_equal(out.t_index, tokens.t_index)
        np.testing.assert_array_equal(out.h_index, tokens.h_index)
        np.testing.assert_array_equal(out.w_index, tokens.w_index)


def test_target_at_or_above_n_is_a_noop():
    tokens = rand_tokens(t_n=8)
    for comp in ALL:
        out = compress(tokens, comp, 99)
        assert out.n_slices == 8, comp.name
        assert np.array_equal(out.embeddings, tokens.embeddings), comp.name


def test_target_below_one_is_rejected():
    tokens = rand_tokens(t_n=4)
    for comp in (CosineMerge(), UniformMerge(), UniformDrop()):
        with pytest.raises(ValueError):
            comp.plan(tokens, 0)


# --- plans stay well-formed -------------------------------------------------


@pytest.mark.parametrize("target", [1, 2, 5, 7, 15])
def test_every_plan_accounts_for_every_slice(target):
    tokens = rand_tokens(t_n=16)
    for comp in ALL:
        plan = comp.plan(tokens, target)
        plan.validate(tokens.n_slices)  # raises if a slice is lost or doubled
        if comp.name != "identity":
            assert plan.n_out == target, comp.name


def test_cosine_merge_only_joins_neighbours_in_time():
    plan = CosineMerge().plan(rand_tokens(t_n=20, seed=3), 6)
    for g in plan.groups:
        assert g == list(range(g[0], g[-1] + 1)), g


def test_cosine_merge_is_deterministic():
    a = CosineMerge().plan(rand_tokens(t_n=24, seed=4), 5)
    b = CosineMerge().plan(rand_tokens(t_n=24, seed=4), 5)
    assert a.groups == b.groups and a.weights == b.weights


def test_duplicate_frames_collapse_first():
    """Two identical slices are the most similar pair, so they merge first."""
    s = np.array([[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 1.0]], [[-1.0, 0.0]]])
    plan = CosineMerge().plan(make_tokens(s), 3)
    assert [1, 2] in plan.groups


def test_uniform_drop_keeps_real_slices_and_discards_the_rest():
    tokens = rand_tokens(t_n=8)
    plan = UniformDrop().plan(tokens, 2)
    assert all(len(g) == 1 for g in plan.groups)
    assert len(plan.dropped) == 6
    out = apply_plan(tokens, plan)
    kept = [g[0] for g in plan.groups]
    np.testing.assert_array_equal(out.as_slices(), tokens.as_slices()[kept])


def test_uniform_merge_uses_equal_runs():
    plan = UniformMerge().plan(rand_tokens(t_n=8), 4)
    assert plan.groups == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert plan.dropped == []


# --- position policies ------------------------------------------------------


def test_policies_disagree_as_designed():
    slice_t = np.array([0, 4, 8, 12])
    plan = MergePlan(groups=[[0, 1], [2, 3]])
    np.testing.assert_array_equal(FirstFrame().assign(slice_t, plan), [0, 8])
    np.testing.assert_array_equal(MeanTime().assign(slice_t, plan), [2, 10])
    np.testing.assert_array_equal(Compact().assign(slice_t, plan), [0, 4])


def test_every_policy_returns_the_models_positions_when_nothing_merges():
    slice_t = np.arange(8) * T_STEP
    plan = MergePlan(groups=[[i] for i in range(8)])
    for policy in (FirstFrame(), MeanTime(), Compact()):
        np.testing.assert_array_equal(policy.assign(slice_t, plan), slice_t), policy.name


def test_compact_reuses_the_models_own_timestamps():
    """Real spacing is uneven (it follows the sampling rate). Compact must
    hand back the model's first k timestamps, not an even ramp."""
    slice_t = np.array([0, 4, 9, 14, 19, 24])
    plan = MergePlan(groups=[[0, 1], [2, 3], [4, 5]])
    np.testing.assert_array_equal(Compact().assign(slice_t, plan), [0, 4, 9])


def test_compact_erases_duration_first_frame_does_not():
    """A long idle stretch: compact flattens it, first_frame keeps the gap."""
    slice_t = np.array([0, 4, 8, 400])
    plan = MergePlan(groups=[[0, 1, 2], [3]])
    assert list(FirstFrame().assign(slice_t, plan)) == [0, 400]
    assert list(Compact().assign(slice_t, plan)) == [0, 4]


def test_mean_time_never_gives_two_slices_the_same_timestamp():
    """Half-up rounding. Python's round() would send 1.5 and 2.5 both to 2."""
    slice_t = np.arange(6)  # step 1 makes .5 means
    plan = MergePlan(groups=[[0, 1], [2, 3], [4, 5]])
    out = MeanTime().assign(slice_t, plan)
    assert list(out) == [1, 3, 5]
    assert len(set(out.tolist())) == 3


def test_timestamps_stay_strictly_increasing():
    tokens = rand_tokens(t_n=32, seed=7)
    for comp in (CosineMerge(), UniformMerge(), UniformDrop()):
        for policy in (FirstFrame(), MeanTime(), Compact()):
            out = compress(tokens, comp, 5, policy)
            assert (np.diff(out.slice_t) > 0).all(), (comp.name, policy.name)


# --- guards -----------------------------------------------------------------


def test_tokens_must_divide_into_slices():
    with pytest.raises(ValueError):
        VisualTokens(np.zeros((5, 2), np.float32), np.zeros(5, int),
                     np.zeros(5, int), np.zeros(5, int), slice_len=2)


def test_time_must_be_constant_inside_a_slice():
    with pytest.raises(ValueError, match="constant"):
        VisualTokens(np.zeros((4, 2), np.float32), np.array([0, 1, 2, 3]),
                     np.zeros(4, int), np.zeros(4, int), slice_len=2)


def test_mismatched_index_length_is_caught():
    with pytest.raises(ValueError):
        VisualTokens(np.zeros((4, 2), np.float32), np.zeros(3, int),
                     np.zeros(4, int), np.zeros(4, int), slice_len=2)


def test_a_plan_that_loses_a_slice_is_rejected():
    tokens = rand_tokens(t_n=4)
    with pytest.raises(ValueError):
        apply_plan(tokens, MergePlan(groups=[[0, 1]]))  # 2 and 3 unaccounted for


def test_weights_must_sum_to_one():
    tokens = rand_tokens(t_n=2)
    with pytest.raises(ValueError, match="sum"):
        apply_plan(tokens, MergePlan(groups=[[0, 1]], weights=[[0.5, 0.4]]))


# --- speed ------------------------------------------------------------------


def test_merge_is_fast_at_real_sizes():
    """256 slices (512 frames) of 120 tokens must merge in seconds."""
    tokens = make_tokens(
        np.cumsum(np.random.RandomState(0).randn(256, 120, 64) * 0.1, axis=0), rows=10
    )
    t0 = time.perf_counter()
    plan = CosineMerge().plan(tokens, 1)
    assert plan.n_out == 1
    assert time.perf_counter() - t0 < 10.0
