"""SPEC-006: benchmark conversion and the multiple-choice grader. CPU only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vtoken.benchmarks import (
    MC_POST_PROMPT, attach_videos, category_counts, index_videos,
    parse_options, stratified, tempcompass_record, unique_ids,
)
from vtoken.data import PublicQA
from vtoken.grade import MultipleChoice, YesNo, extract_choice, grader_for
from vtoken.metrics import accuracy_table, format_table, has_categories, write_csv
from vtoken.model import StubVLM
from vtoken.sweep import SweepConfig, check_control, run_sweep
from vtoken.types import QType, Sample

INLINE = ("What is the direction of the panning in the video? "
          "A. left to right B. right to left C. up and down D. circular motion")
LINES = "What is the man doing?\nA. dunking a basketball\nB. dribbling a basketball\nC. passing a basketball"
OPTS = {"A": "left to right", "B": "right to left", "C": "up and down", "D": "circular motion"}


def row(question=INLINE, answer="A. left to right", dim="direction", vid="1089810425"):
    return {"video_id": vid, "question": question, "answer": answer, "dim": dim}


# ---- options ------------------------------------------------------------


def test_options_parse_inline():
    assert parse_options(INLINE) == OPTS


def test_options_parse_on_separate_lines():
    assert parse_options(LINES) == {
        "A": "dunking a basketball", "B": "dribbling a basketball",
        "C": "passing a basketball",
    }


def test_options_need_a_run_starting_at_a():
    assert parse_options("Is the man dunking?") == {}
    assert parse_options("Plan B. is better") == {}


# ---- conversion ---------------------------------------------------------


def test_record_has_the_manifest_shape():
    rec = tempcompass_record(row())
    assert rec["answer"] == "A"
    assert rec["qtype"] == "temporal"
    assert rec["video_path"] == "1089810425.mp4"
    assert rec["question"] == INLINE + MC_POST_PROMPT
    assert rec["meta"]["category"] == "direction"
    assert rec["meta"]["grader"] == "mc"
    assert rec["meta"]["options"] == OPTS


def test_record_keeps_reverse_video_ids():
    rec = tempcompass_record(row(vid="1089810425_reverse"))
    assert rec["video_path"] == "1089810425_reverse.mp4"


def test_record_rejects_an_answer_that_is_not_an_option():
    with pytest.raises(ValueError):
        tempcompass_record(row(answer="E. diagonal"))


def test_record_rejects_a_question_without_options():
    with pytest.raises(ValueError):
        tempcompass_record(row(question="What is happening?"))


def test_yes_no_record():
    rec = tempcompass_record(
        {"video_id": "1", "question": "Is the man dunking?", "answer": "Yes", "dim": "action"},
        task="yes_no",
    )
    assert rec["answer"] == "yes" and rec["meta"]["grader"] == "yesno"


def test_same_video_different_questions_get_different_ids():
    a = tempcompass_record(row())
    b = tempcompass_record(row(question=LINES, answer="A. dunking a basketball"))
    assert a["sample_id"] != b["sample_id"]


def test_unique_ids_numbers_exact_repeats():
    recs = unique_ids([tempcompass_record(row()) for _ in range(3)])
    assert len({r["sample_id"] for r in recs}) == 3


def test_stratified_is_balanced_and_reproducible():
    recs = unique_ids(
        [tempcompass_record(row(dim=d, vid=str(i))) for d in ("action", "speed", "order")
         for i in range(10)]
    )
    a = stratified(recs, 4, seed=1)
    assert category_counts(a) == {"action": 4, "order": 4, "speed": 4}
    assert a == stratified(recs, 4, seed=1)
    assert a != stratified(recs, 4, seed=2)


def test_stratified_keeps_small_categories_whole():
    recs = unique_ids([tempcompass_record(row(vid=str(i))) for i in range(3)])
    assert len(stratified(recs, 20)) == 3


def test_videos_are_found_in_subfolders(tmp_path: Path):
    (tmp_path / "videos" / "deep").mkdir(parents=True)
    (tmp_path / "videos" / "deep" / "1089810425.mp4").write_bytes(b"x")
    videos = index_videos(tmp_path)
    recs, missing = attach_videos(
        [tempcompass_record(row()), tempcompass_record(row(vid="404"))], videos
    )
    assert recs[0]["video_path"] == str(Path("videos") / "deep" / "1089810425.mp4")
    assert missing == ["404"]


# ---- reading the model's choice ------------------------------------------


@pytest.mark.parametrize("said", [
    "B", "B.", "(B)", "B) right to left", "B. right to left", "B: right to left",
    "Best option: B", "The answer is B.", "Answer: (B)", "Option B",
    "I think the answer is B.", "<think>pans left</think><answer>B</answer>",
    "B right to left", "right to left", "The camera pans right to left.",
])
def test_choice_is_read_from_many_phrasings(said):
    assert extract_choice(said, OPTS) == "B"


@pytest.mark.parametrize("said", [
    "", "I cannot tell.", "A person walks through the frame",
    "either left to right or right to left",
])
def test_unreadable_answers_are_none(said):
    assert extract_choice(said, OPTS) is None


def test_an_option_text_inside_another_counts_once():
    opts = {"A": "left", "B": "left to right"}
    assert extract_choice("it moves left to right", opts) == "B"
    assert extract_choice("it moves left", opts) == "A"


def test_mc_grader_uses_the_samples_options():
    s = Sample("x", Path("v.mp4"), INLINE, "B", QType.TEMPORAL,
               {"grader": "mc", "options": OPTS})
    g = grader_for(s)
    assert isinstance(g, MultipleChoice)
    assert g.grade(s, "right to left")
    assert g.grade(s, "B.")
    assert not g.grade(s, "A.")
    assert not g.grade(s, "no idea")          # unreadable counts as wrong


def test_mc_grader_without_a_sample():
    g = MultipleChoice()
    assert g.correct("B", "B. right to left")
    assert g.correct("it goes right to left", "B. right to left")
    assert not g.correct("C", "B. right to left")


def test_grader_for_falls_back_to_the_qtype_default():
    s = Sample("x", Path("v.mp4"), "Is anyone there?", "yes", QType.OBJECT)
    assert isinstance(grader_for(s), YesNo)


def test_grader_for_rejects_an_unknown_name():
    s = Sample("x", Path("v.mp4"), "q", "a", QType.OBJECT, {"grader": "nope"})
    with pytest.raises(KeyError):
        grader_for(s)


# ---- end to end on the stub ----------------------------------------------


def test_a_benchmark_manifest_runs_through_the_sweep(tmp_path: Path):
    recs = unique_ids(
        [tempcompass_record(row(dim=d, vid=f"{d}{i}"))
         for d in ("direction", "speed") for i in range(6)]
    )
    manifest = tmp_path / "tc.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in recs) + "\n")

    results = run_sweep(StubVLM(n_slices=8), PublicQA(manifest),
                        SweepConfig(ratios=[1, 2, 8], verbose=False))
    assert has_categories(results)
    assert {r.category for r in results} == {"direction", "speed"}
    assert check_control(results)[0]

    table = accuracy_table(results, compressor="cosine_merge", by="category")
    assert set(table[1]) == {"overall", "n", "direction", "speed"}
    assert "direction" in format_table(table)

    out = write_csv(results, tmp_path / "r.csv")
    assert "category" in out.read_text().splitlines()[0].split(",")


def test_tables_without_categories_are_unchanged():
    s = [Sample(f"s{i}", Path("v.mp4"), "Is anyone there?", "yes", QType.OBJECT)
         for i in range(4)]
    from vtoken.data import InMemoryQA

    results = run_sweep(StubVLM(n_slices=8), InMemoryQA(s),
                        SweepConfig(ratios=[1, 2], verbose=False))
    assert not has_categories(results)
    assert "object" in accuracy_table(results)[1]
