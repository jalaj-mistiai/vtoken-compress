"""Graders, datasets, and the full sweep against the stub model.

The point of StubVLM is that this file runs the entire harness end to end
on CPU in about a second, so wiring bugs are caught before any GPU time is
spent.
"""

import json
from pathlib import Path

import pytest

from vtoken.data import InMemoryQA, InternalQA, JsonlQA, PublicQA
from vtoken.grade import (
    Contains,
    ExactMatch,
    Normalized,
    NumericMatch,
    YesNo,
    first_number,
    normalize,
    polarity,
)
from vtoken.metrics import accuracy_table, format_table, write_csv
from vtoken.model import StubVLM
from vtoken.sweep import SweepConfig, check_control, run_sweep
from vtoken.types import QType, Sample


def mk(sid: str, q: str, a: str, t: QType) -> Sample:
    return Sample(sid, Path("/nonexistent.mp4"), q, a, t)


SAMPLES = [
    mk("s1", "is anyone wearing a hard hat?", "yes", QType.OBJECT),
    mk("s2", "how many people enter the bay?", "3", QType.COUNT),
    mk("s3", "is the forklift left of the pallet?", "no", QType.SPATIAL),
    mk("s4", "does the truck arrive before the worker?", "yes", QType.TEMPORAL),
]


def quiet(**kw) -> SweepConfig:
    return SweepConfig(verbose=False, **kw)


# --- graders ----------------------------------------------------------------


def test_normalize_strips_articles_and_punctuation():
    assert normalize("The  worker, yes!") == "worker yes"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Yes, a worker is on the ladder.", True),
        ("no", False),
        ("Nope.", False),
        ("The ladder is tall.", None),
        ("", None),
    ],
)
def test_polarity(text, expected):
    assert polarity(text) is expected


@pytest.mark.parametrize(
    "text,expected",
    [("3", 3), ("about 4 people", 4), ("three", 3), ("none here", None)],
)
def test_first_number(text, expected):
    assert first_number(text) == expected


def test_yesno_forgives_verbosity():
    g = YesNo()
    assert g.correct("Yes, one worker without a harness.", "yes")
    assert not g.correct("No, everyone is harnessed.", "yes")


def test_yesno_falls_back_for_non_binary():
    assert YesNo().correct("a forklift", "the forklift")


def test_numeric_reads_through_prose():
    assert NumericMatch().correct("I count 3 people.", "3")
    assert not NumericMatch().correct("I count 4 people.", "3")


def test_grader_strictness_is_ordered():
    """exact <= normalized <= contains, on the same pair."""
    pred, exp = "Yes, the worker.", "yes"
    assert not ExactMatch().correct(pred, exp)
    assert not Normalized().correct(pred, exp)
    assert Contains().correct(pred, exp)


# --- datasets ---------------------------------------------------------------


def _write_manifest(path: Path) -> None:
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": s.sample_id, "video_path": "x.mp4",
                    "question": s.question, "answer": s.answer,
                    "qtype": s.qtype.value,
                }
            )
            for s in SAMPLES
        )
    )


def test_jsonl_roundtrip(tmp_path):
    p = tmp_path / "qa.jsonl"
    _write_manifest(p)
    loaded = list(PublicQA(p, video_root=tmp_path))
    assert len(loaded) == 4
    assert loaded[3].qtype is QType.TEMPORAL
    assert loaded[0].video_path.parent == tmp_path


def test_jsonl_reports_the_bad_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"sample_id": "a"}\n')
    with pytest.raises(ValueError, match="missing"):
        list(JsonlQA(p))


def test_limit_and_qtype_filter(tmp_path):
    p = tmp_path / "qa.jsonl"
    _write_manifest(p)
    assert len(list(JsonlQA(p, limit=2))) == 2
    assert len(list(JsonlQA(p, qtypes={QType.TEMPORAL}))) == 1


def test_internal_refuses_a_manifest_inside_the_repo():
    """The data policy is enforced, not merely documented."""
    inside = Path(__file__).resolve().parents[1] / "data" / "internal.jsonl"
    with pytest.raises(ValueError, match="inside the repo"):
        InternalQA(inside)


# --- the sweep --------------------------------------------------------------


def test_sweep_row_count():
    results = run_sweep(
        StubVLM(n_slices=8), InMemoryQA(SAMPLES),
        quiet(ratios=[1, 2, 4], compressors=["cosine_merge", "uniform_drop"]),
    )
    per_sample = 1 + 1 + 2 * 1 * 2  # identity + stock + 2 compressors x 1 policy x 2 ratios
    assert len(results) == len(SAMPLES) * per_sample


def test_every_row_is_marked_as_stub():
    """Stub output must never be mistakable for a measurement."""
    results = run_sweep(StubVLM(n_slices=8), InMemoryQA(SAMPLES), quiet(ratios=[1, 4]))
    assert all(r.compressor.startswith("stub:") for r in results)


def test_identity_agrees_with_stock():
    results = run_sweep(StubVLM(n_slices=8), InMemoryQA(SAMPLES), quiet(ratios=[1, 2]))
    ok, msg = check_control(results)
    assert ok, msg


def test_control_needs_stock_rows():
    results = run_sweep(
        StubVLM(n_slices=8), InMemoryQA(SAMPLES), quiet(ratios=[1, 2], include_stock=False)
    )
    ok, msg = check_control(results)
    assert not ok and "stock" in msg


def test_compression_hits_the_requested_ratio():
    results = run_sweep(StubVLM(n_slices=32), InMemoryQA(SAMPLES), quiet(ratios=[1, 4, 32]))
    for r in results:
        assert r.n_tokens_out == r.n_slices_out * (r.n_tokens_in // r.n_slices_in)
        if not r.compressor.endswith("stock"):
            assert r.n_slices_out == 32 // r.target_ratio


def test_short_clips_bottom_out_at_one_slice():
    """4 slices cannot be compressed 32x; the row is still recorded honestly."""
    results = run_sweep(
        StubVLM(n_slices=4), InMemoryQA(SAMPLES[:1]),
        quiet(ratios=[1, 8, 32], compressors=["cosine_merge"]),
    )
    high = [r for r in results if r.target_ratio in (8, 32)]
    assert len(high) == 2
    assert all(r.n_slices_out == 1 and r.ratio == 4.0 for r in high)


def test_unknown_names_fail_before_any_work():
    with pytest.raises(KeyError, match="nonexistent"):
        run_sweep(StubVLM(), InMemoryQA(SAMPLES[:1]), quiet(compressors=["nonexistent"]))
    with pytest.raises(KeyError, match="sideways"):
        run_sweep(StubVLM(), InMemoryQA(SAMPLES[:1]), quiet(policies=["sideways"]))


def test_on_sample_is_called_for_checkpointing():
    seen = []
    run_sweep(
        StubVLM(n_slices=8), InMemoryQA(SAMPLES),
        quiet(ratios=[1, 2], on_sample=lambda rs: seen.append(len(rs))),
    )
    assert len(seen) == len(SAMPLES) and seen == sorted(seen)


# --- reporting --------------------------------------------------------------


def test_accuracy_table_is_keyed_by_ratio_and_split_by_qtype():
    results = run_sweep(StubVLM(n_slices=8), InMemoryQA(SAMPLES * 5), quiet(ratios=[1, 2, 4]))
    table = accuracy_table(results, compressor="cosine_merge")
    assert set(table) == {1, 2, 4}
    for entry in table.values():
        assert "overall" in entry and QType.TEMPORAL.value in entry
    assert "ratio" in format_table(table)


def test_csv_keeps_the_raw_prediction(tmp_path):
    results = run_sweep(StubVLM(n_slices=8), InMemoryQA(SAMPLES[:1]), quiet(ratios=[1, 2]))
    out = write_csv(results, tmp_path / "r.csv")
    header = out.read_text().splitlines()[0]
    for col in ("ratio", "target_ratio", "qtype", "predicted", "prefill_ms", "decode_ms"):
        assert col in header
    assert not (tmp_path / "r.csv.tmp").exists()
