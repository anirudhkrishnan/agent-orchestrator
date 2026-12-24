"""Tests for the score-integrity gate.

Guards that the stamped-score signature (distinct outputs, identical scores)
is detected, while genuine judging and deterministic tasks pass.
"""

from __future__ import annotations

import pytest

from orchestrator.evaluation.integrity import cell_key, check_score_integrity, first_few


def _batch(item_id, candidate, task, scn, output):
    return {"item_id": item_id, "candidate": candidate, "task_id": task,
            "scenario_id": scn, "candidate_output": output}


def _score(item_id, q):
    return {"item_id": item_id, "candidate_scores": {"mean_quality_score": q}}


def _score_v1(item_id, q):
    """v1 flat shape — mean_quality_score at the top level, no nesting."""
    return {"item_id": item_id, "scores": {"quality": q}, "mean_quality_score": q}


def _make_run(cells):
    """cells: list of (candidate, task, scn, [(output, score), ...])."""
    batch, scores = [], []
    for i, (cand, task, scn, pairs) in enumerate(cells):
        for j, (out, q) in enumerate(pairs):
            iid = f"{cand}::{task}::{scn}::sample-{j}-{i}"
            batch.append(_batch(iid, cand, task, scn, out))
            scores.append(_score(iid, q))
    return batch, scores


def test_stamped_run_fails():
    """Distinct outputs, identical scores across many cells → FAIL."""
    cells = []
    for k in range(10):
        # 3 distinct outputs, all scored 75.0 (the stamping signature)
        cells.append(("ollama/qwen3:8b", "summary_synthesis", f"scn-{k}",
                      [(f"out-A-{k}", 75.0), (f"out-B-{k}", 75.0), (f"out-C-{k}", 75.0)]))
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert r.multi_output_cells == 10
    assert r.zero_variance_cells == 10
    assert r.zero_variance_fraction == 1.0
    assert len(r.suspicious_cells) == 10


def test_genuine_judging_passes():
    """Distinct outputs with varied scores → PASS (low zero-variance fraction)."""
    cells = []
    for k in range(10):
        cells.append(("ollama/qwen3:8b", "summary_synthesis", f"scn-{k}",
                      [(f"out-A-{k}", 80.0 + k), (f"out-B-{k}", 85.0 + k), (f"out-C-{k}", 90.0)]))
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores)
    assert r.passed
    assert r.zero_variance_fraction < 0.7


def test_deterministic_task_not_flagged():
    """Identical outputs (deterministic) → single-output cells → excluded, PASS."""
    cells = []
    for k in range(10):
        # All 3 samples identical output AND identical score — legit determinism
        cells.append(("ollama/gemma4:e4b", "entity_extraction", f"scn-{k}",
                      [("[\"Acme Corp\"]", 100.0), ("[\"Acme Corp\"]", 100.0), ("[\"Acme Corp\"]", 100.0)]))
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores)
    assert r.passed
    assert r.multi_output_cells == 0  # all single-output → excluded


def test_empty_output_scored_as_real_fails():
    """An empty/whitespace output scored as real quality fails the gate —
    even as a single-output cell (the thinking-mode blind spot)."""
    cells = [
        ("ollama/qwen5:8b", "document_qa", "scn-0", [("", 88.0), ("", 88.0), ("", 88.0)]),
        ("ollama/qwen5:8b", "document_qa", "scn-1", [("   ", 90.0)]),
    ]
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert len(r.empty_scored_cells) == 2


def test_points_for_an_empty_output_are_named():
    r = check_score_integrity(*_make_run([("m", "t", "scn-0", [("", 90.0)])]))
    assert "EMPTY-SCORED: 1 cell(s)" in r.note
    assert "1 empty-output cell(s) scored as real" in r.summary()


def test_empty_output_scored_zero_passes():
    """Empty output correctly scored 0 (judge did its job) does NOT fail."""
    cells = [("ollama/qwen5:8b", "document_qa", "scn-0", [("", 0.0), ("", 0.0)])]
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores)
    assert r.passed
    assert r.empty_scored_cells == []


def test_below_min_signal_passes():
    """Too few multi-output cells → not enough signal → PASS even if uniform."""
    cells = [("ollama/qwen3:8b", "summary_synthesis", "scn-0",
              [("out-A", 75.0), ("out-B", 75.0)])]  # only 1 multi-output cell
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores, min_multi_output_cells=5)
    assert r.passed
    assert "too little signal" in r.note.lower()


def test_v1_flat_score_shape_handled():
    """Regression: v1-flat judge scores (top-level mean_quality_score) must be
    read, not misread as None (which caused false zero-variance positives or a
    TypeError in max())."""
    cells = []
    for k in range(10):
        cells.append(("m", "t", f"scn-{k}",
                      [(f"out-A-{k}", 80.0 + k), (f"out-B-{k}", 90.0)]))
    batch, scores = [], []
    for i, (cand, task, scn, pairs) in enumerate(cells):
        for j, (out, q) in enumerate(pairs):
            iid = f"{cand}::{task}::{scn}::sample-{j}-{i}"
            batch.append(_batch(iid, cand, task, scn, out))
            scores.append(_score_v1(iid, q))
    r = check_score_integrity(batch, scores)
    # Varied scores on distinct outputs → genuine judging → PASS, no crash.
    assert r.passed
    assert r.multi_output_cells == 10
    assert r.zero_variance_cells == 0


def test_v1_flat_stamped_run_still_detected():
    """Stamping detection must work on v1-shape files too."""
    batch, scores = [], []
    for k in range(10):
        for j, out in enumerate([f"out-A-{k}", f"out-B-{k}"]):
            iid = f"m::t::scn-{k}::sample-{j}"
            batch.append(_batch(iid, "m", "t", f"scn-{k}", out))
            scores.append(_score_v1(iid, 75.0))  # identical score everywhere
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert r.zero_variance_fraction == 1.0


def test_empty_output_detected_per_item_in_mixed_cell():
    """Regression: an empty output scored non-zero must be flagged even when
    the cell ALSO contains real outputs (previously only all-empty cells were
    checked)."""
    cells = [
        ("m", "t", "scn-0", [("real output", 85.0), ("", 90.0)]),
    ]
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert len(r.empty_scored_cells) == 1
    assert r.empty_scored_cells[0].score == 90.0


def test_errored_sample_does_not_mask_stamping():
    """Regression: an errored (empty, scored-0) sample must not inject fake
    score variance that hides identical scores on the cell's real outputs."""
    cells = []
    for k in range(10):
        # Two DISTINCT real outputs with identical scores (stamping) plus one
        # errored sample correctly scored 0.
        cells.append(("m", "t", f"scn-{k}",
                      [(f"out-A-{k}", 75.0), (f"out-B-{k}", 75.0), ("", 0.0)]))
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores)
    assert r.multi_output_cells == 10
    assert r.zero_variance_cells == 10
    assert not r.passed


def test_mixed_run_at_threshold():
    """A run that's partly stamped but below the fail fraction passes; above fails."""
    # 10 cells: 6 zero-variance, 4 varied → 60% → under default 0.7 → PASS
    cells = []
    for k in range(6):
        cells.append(("m", "t", f"z-{k}", [(f"a{k}", 70.0), (f"b{k}", 70.0)]))
    for k in range(4):
        cells.append(("m", "t", f"v-{k}", [(f"a{k}", 70.0), (f"b{k}", 88.0)]))
    batch, scores = _make_run(cells)
    r = check_score_integrity(batch, scores)
    assert r.zero_variance_fraction == 0.6
    assert r.passed
    # Tighten the threshold below 0.6 → now fails
    r2 = check_score_integrity(batch, scores, zero_variance_fail_frac=0.5)
    assert not r2.passed


# --- every answer needs exactly one score of its own ------------------------


def _scored_run(n=3):
    """n answers to one task, each with its own score."""
    return _make_run([("m", "t", f"scn-{k}", [(f"out-{k}", 80.0 + k)]) for k in range(n)])


def test_fully_scored_run_is_complete():
    r = check_score_integrity(*_scored_run())
    assert r.passed
    assert r.complete


def test_answer_the_judge_skipped_fails():
    """A bad answer that never got a score would otherwise just drop out of the
    median and make its model look better."""
    batch, scores = _scored_run()
    skipped = scores.pop()["item_id"]
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert not r.complete
    assert r.unscored_items == [skipped]
    assert skipped in r.note
    assert "1 answer(s) without a score" in r.summary()


@pytest.mark.parametrize(
    "score", [None, "", "n/a", True, [90], float("nan"), float("inf"), -1, 100.4, pytest.param(10**400, id="huge")]
)
def test_score_that_is_not_a_number_from_0_to_100_counts_as_missing(score):
    batch, scores = _scored_run()
    scores[0]["candidate_scores"]["mean_quality_score"] = score
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert r.unscored_items == [batch[0]["item_id"]]


@pytest.mark.parametrize("score", [0, 100, "87.5", 100.00000000000001])
def test_usable_scores_pass(score):
    """100.00000000000001 is what weights such as 0.55 and 0.45 really add up to."""
    batch, scores = _scored_run()
    scores[0]["candidate_scores"]["mean_quality_score"] = score
    assert check_score_integrity(batch, scores).passed


@pytest.mark.parametrize("tag_on", ["entry", "candidate_scores"])
def test_answer_the_judge_failed_on_counts_as_missing(tag_on):
    """The bundled judge writes a tagged 0 when it can't score an answer. That 0
    is not a verdict on the answer."""
    batch, scores = _scored_run()
    scores[0] = _score(batch[0]["item_id"], 0.0)
    (scores[0] if tag_on == "entry" else scores[0][tag_on])["judge_error"] = True
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert r.unscored_items == [batch[0]["item_id"]]
    assert "judge_error" in r.note  # else a real score next to a forgotten tag is a riddle


@pytest.mark.parametrize("candidate_scores", [None, {}, [], {"mean_quality_score": None}])
def test_flat_score_does_not_stand_in_for_an_unusable_nested_one(candidate_scores):
    """The report reads `candidate_scores` wherever it is there, so the gate must too."""
    batch, scores = _scored_run()
    scores[0] = {**_score_v1(batch[0]["item_id"], 99.0), "candidate_scores": candidate_scores}
    assert check_score_integrity(batch, scores).unscored_items == [batch[0]["item_id"]]


@pytest.mark.parametrize("scores", [{"scores": []}, ["x"], [None], [{"item_id": 5}], [{"item_id": ["x"]}]])
def test_score_file_of_another_shape_fails(scores):
    batch, _ = _scored_run(1)
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert r.unscored_items == [batch[0]["item_id"]]


@pytest.mark.parametrize("item", [None, "x", 5])
def test_batch_item_that_is_no_object_fails(item):
    batch, scores = _scored_run()
    r = check_score_integrity([*batch, item], scores)
    assert not r.complete
    assert len(r.unmatched_ids) == 1


def test_number_as_an_id_gets_the_right_reason():
    batch = [{**_batch(k, "m", "t", f"scn-{k}", "out")} for k in range(2)]
    r = check_score_integrity(batch, [_score(k, 90.0) for k in range(2)])
    assert not r.complete
    assert "not text" in r.note
    assert "no answers" not in r.note


def test_no_gold_answer_scored_at_all_fails():
    batch, scores = _scored_run(2)
    for item in batch:
        item["baseline_output"] = "gold"
    r = check_score_integrity(batch, scores)
    assert not r.complete
    assert r.unscored_baselines == [item["item_id"] for item in batch]
    assert "2 gold answer(s) without a score" in r.summary()


@pytest.mark.parametrize(
    "second", [{}, {"baseline_scores": {"mean_quality_score": 0, "judge_error": True}}]
)
def test_gold_answer_without_a_score_fails(second):
    """With one scenario's gold score missing, `% of judge` would divide the
    answers to all scenarios by the gold answers to some of them."""
    batch, scores = _scored_run(2)
    for item in batch:
        item["baseline_output"] = "gold"
    scores[0]["baseline_scores"] = {"mean_quality_score": 95.0}
    scores[1].update(second)
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert not r.complete
    assert r.unscored_items == []
    assert r.unscored_baselines == [batch[1]["item_id"]]
    assert batch[1]["item_id"] in r.note


@pytest.mark.parametrize("where", ["batch", "scores"])
def test_gold_answers_for_some_scenarios_only_fail(where):
    """The same skew, from a batch whose gold answers were only partly filled in."""
    batch, scores = _scored_run(3)
    if where == "batch":
        batch[0]["baseline_output"] = "gold"
    scores[0]["baseline_scores"] = {"mean_quality_score": 95.0}
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert not r.complete
    assert r.unscored_baselines == [batch[1]["item_id"], batch[2]["item_id"]]


@pytest.mark.parametrize("gap", [{}, {"baseline_output": " "}])
def test_number_for_a_gold_answer_that_is_not_there_does_not_fill_the_gap(gap):
    """A judge that writes 0 for a missing gold answer would lift every model's
    `% of judge`."""
    batch, scores = _scored_run(3)
    batch[0]["baseline_output"] = "gold"
    batch[1].update(gap)
    batch[2]["baseline_output"] = "gold"
    for entry in scores:
        entry["baseline_scores"] = {"mean_quality_score": 0.0}
    r = check_score_integrity(batch, scores)
    assert not r.complete
    assert r.unscored_baselines == [batch[1]["item_id"]]
    assert "baselines.json" in r.note


def test_gold_scores_pass_when_the_batch_holds_no_gold_answer():
    """Hand-made batches often leave the gold answers in a file of their own."""
    batch, scores = _scored_run(3)
    for entry in scores:
        entry["baseline_scores"] = {"mean_quality_score": 95.0}
    assert check_score_integrity(batch, scores).passed


def _run_with_gold(gold_scores):
    """Three scenarios with two answers each, and a score for the gold answer next to each."""
    batch, scores = _make_run([
        ("m", "t", f"scn-{k}", [(f"a-{k}", 40.0 + k), (f"b-{k}", 45.0 + k)]) for k in range(3)
    ])
    for item, entry, gold in zip(batch, scores, gold_scores, strict=True):
        item["baseline_output"] = "gold"
        entry["baseline_scores"] = {"mean_quality_score": gold}
    return batch, scores


def test_gold_scores_copied_from_the_answers_fail():
    """The judge wrote every answer's own score next to it, so each model would
    reach 100% of the judge, a bad one too."""
    r = check_score_integrity(*_run_with_gold([40.0, 45.0, 41.0, 46.0, 42.0, 47.0]))
    assert r.gold_copied
    assert not r.passed
    assert r.complete  # a human may know better
    assert "GOLD COPIED" in r.note
    assert "copied gold scores" in r.summary()


@pytest.mark.parametrize("gold_scores", [
    [95.0, 94.0, 95.0, 96.0, 95.0, 95.0],  # judged each time, a little apart
    [40.0, 45.0, 41.0, 46.0, 42.0, 95.0],  # one gold answer got its own score
])
def test_gold_scores_of_their_own_pass(gold_scores):
    assert check_score_integrity(*_run_with_gold(gold_scores)).passed


def test_answers_as_good_as_their_gold_answer_pass():
    """Equal scores alone prove nothing: here each gold answer has one score."""
    batch, scores = _scored_run(6)
    for item, entry in zip(batch, scores, strict=True):
        item["baseline_output"] = "gold"
        entry["baseline_scores"] = dict(entry["candidate_scores"])
    assert check_score_integrity(batch, scores).passed


@pytest.mark.parametrize("n_answers,passed", [(4, True), (5, False)])
def test_a_handful_of_equal_gold_scores_passes(n_answers, passed):
    batch, scores = _make_run([
        ("m", "t", "scn-0", [(f"a-{k}", 90.0 + k) for k in range(n_answers)])
    ])
    for item, entry in zip(batch, scores, strict=True):
        item["baseline_output"] = "gold"
        entry["baseline_scores"] = dict(entry["candidate_scores"])
    assert check_score_integrity(batch, scores).passed is passed


# --- Batches made by hand ----------------------------------------------------


@pytest.mark.parametrize("answer", [{"name": "Acme"}, ["a", "b"], 42, False])
def test_answer_that_is_not_text_is_an_answer(answer):
    """Natural for extraction tasks. It used to end in a traceback."""
    batch, scores = _scored_run()
    batch[0]["candidate_output"] = answer
    assert check_score_integrity(batch, scores).passed


def test_copied_scores_are_found_among_answers_that_are_not_text():
    r = check_score_integrity(*_make_run([
        ("m", "t", f"scn-{k}", [({"v": 1}, 90.0), ({"v": 2}, 90.0)]) for k in range(6)
    ]))
    assert r.zero_variance_cells == 6


def test_null_as_an_answer_is_an_empty_one():
    batch, scores = _scored_run()
    batch[0]["candidate_output"] = None
    assert check_score_integrity(batch, scores).empty_scored_cells
    scores[0] = _score(batch[0]["item_id"], 0.0)
    assert check_score_integrity(batch, scores).passed


@pytest.mark.parametrize("field", ["candidate", "task_id", "scenario_id", "candidate_output"])
def test_item_without_a_field_is_named(field):
    batch, scores = _scored_run()
    del batch[0][field]
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert not r.complete
    assert r.incomplete_items == [f"{batch[0]['item_id']} ({field})"]
    assert "INCOMPLETE" in r.note
    assert "thinking-mode" not in r.note  # an answer under another name is not an empty one
    assert "1 item(s) that lack a field" in r.summary()


def test_item_that_names_its_cell_nowhere_lacks_all_three():
    r = check_score_integrity(
        [{"item_id": "q-1", "candidate_output": "x"}], [_score("q-1", 90.0)]
    )
    assert r.incomplete_items == ["q-1 (candidate, task_id, scenario_id)"]


def test_cell_key_is_text():
    """The manifest and the routing table name their tasks in text."""
    assert cell_key({"candidate": "m", "task_id": 7, "scenario_id": 0}) == ("m", "7", "0")


@pytest.mark.parametrize("count", ["5", 2.0, [1]])
def test_sample_count_that_is_no_whole_number_is_named(count):
    batch, scores = _scored_run()
    batch[0]["sample_count"] = count
    [item] = check_score_integrity(batch, scores).incomplete_items
    assert "sample_count" in item


def test_scenario_may_be_the_number_zero():
    batch, scores = _scored_run()
    for k, item in enumerate(batch):
        item["item_id"] = scores[k]["item_id"] = f"q-{k}"
        item["scenario_id"] = k
    assert check_score_integrity(batch, scores).passed


def test_old_batch_whose_ids_name_the_cell_passes():
    batch, scores = _scored_run()
    for item in batch:
        del item["candidate"], item["task_id"], item["scenario_id"]
    assert check_score_integrity(batch, scores).passed


def test_score_for_an_answer_outside_the_batch_fails():
    batch, scores = _scored_run()
    scores.append(_score("m::t::scn-0::left-over", 99.0))
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert not r.complete
    assert r.unmatched_ids == ["m::t::scn-0::left-over"]


def test_two_scores_for_one_answer_fail():
    """Both would count in the median, and the check would see only the last."""
    batch, scores = _scored_run()
    scores.append(_score(batch[0]["item_id"], 99.0))
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert r.unmatched_ids == [batch[0]["item_id"]]
    assert "UNMATCHED" in r.note
    assert "1 item_id(s) that fit no single answer" in r.summary()


def test_answers_that_share_an_id_fail():
    """With one id for several answers, no score can be tied to its answer."""
    batch, scores = _scored_run(1)
    batch.append({**batch[0], "candidate_output": "another answer"})
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert r.unmatched_ids == [batch[0]["item_id"]]


def test_entries_without_an_id_fail():
    batch, scores = _scored_run()
    scores.append({"candidate_scores": {"mean_quality_score": 99.0}})
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert len(r.unmatched_ids) == 1


def test_batch_without_answers_fails():
    """Nothing was judged, so nothing passed."""
    r = check_score_integrity([], [])
    assert not r.passed
    assert not r.complete
    assert "no answers" in r.note
    assert "no answers" in r.summary()


def test_long_lists_of_skipped_answers_are_shortened():
    batch, _ = _scored_run(40)
    r = check_score_integrity(batch, [])
    assert len(r.unscored_items) == 40
    assert "and 30 more" in r.note


def test_ten_ids_are_not_shortened():
    ids = [str(k) for k in range(11)]
    assert first_few(ids[:10]) == ", ".join(ids[:10])
    assert first_few(ids).endswith("9 and 1 more")


def test_stamped_run_is_still_complete():
    """Copied scores are a separate finding: every answer does have a score."""
    batch, scores = _make_run([
        ("m", "t", f"scn-{k}", [(f"a-{k}", 75.0), (f"b-{k}", 75.0)]) for k in range(10)
    ])
    r = check_score_integrity(batch, scores)
    assert not r.passed
    assert r.complete


def test_one_model_with_copied_scores_fails_next_to_an_honest_one():
    """Over both models that is half the cells, which the overall limit lets through."""
    r = check_score_integrity(*_make_run(
        [("honest", "t", f"scn-{k}", [("a", 80.0 + k), ("b", 85.0 + k)]) for k in range(6)]
        + [("copied", "t", f"scn-{k}", [("a", 97.0), ("b", 97.0)]) for k in range(6)]
    ))
    assert r.zero_variance_fraction == 0.5
    assert not r.passed
    assert r.complete
    assert r.stamped_models == ["copied"]
    assert "copied: 6 of 6" in r.note
    assert "copied" in r.summary() and "honest" not in r.summary()


def test_copied_scores_spread_over_many_models_fail():
    """No model has enough cells to be judged on its own, but all together do."""
    r = check_score_integrity(*_make_run([
        (f"m-{k}", "t", "scn-0", [("a", 97.0), ("b", 97.0)]) for k in range(5)
    ]))
    assert not r.passed
    assert r.stamped_models == []
    assert "over all models" in r.note
    assert "over all models" in r.summary()


def test_model_with_few_cells_is_not_judged_on_its_own():
    r = check_score_integrity(*_make_run(
        [("honest", "t", f"scn-{k}", [("a", 80.0 + k), ("b", 85.0 + k)]) for k in range(6)]
        + [("few", "t", f"scn-{k}", [("a", 97.0), ("b", 97.0)]) for k in range(4)]
    ))
    assert r.passed


@pytest.mark.parametrize("n_cells,ran", [(4, False), (5, True)])
def test_summary_says_when_there_was_too_little_to_check_for_copies(n_cells, ran):
    r = check_score_integrity(*_make_run([
        ("m", "t", f"scn-{k}", [("a", 80.0 + k), ("b", 85.0 + k)]) for k in range(n_cells)
    ]))
    assert r.passed
    assert ("not checked for copied scores" in r.summary()) is not ran
