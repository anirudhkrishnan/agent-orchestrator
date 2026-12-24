"""Unit tests for the tiered routing module.

They use synthetic data, the shipped example runs and temporary folders; no
network.
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import pytest
import yaml

from orchestrator.tiered.cli import main as cli_main
from orchestrator.audit.config import _DEFAULT_PRICING_ENTRIES
from orchestrator.tiered import dry_run
from orchestrator.tiered.dry_run import (
    COST_WEIGHTS,
    analyze_workflow,
    classify_call,
    load_frontier_quality,
    load_oss_quality,
    render_dry_run_report,
)
from orchestrator.tiered.routing_table import (
    _agg,
    _pick,
    build_routing_table,
    load_frontier_per_task,
    load_oss_per_task,
)


# ---------------------------------------------------------------------------
# Fixtures: synthetic quality dicts
# ---------------------------------------------------------------------------

def _make_frontier_q(
    task: str,
    scn: str,
    mid: float,
    low: float,
) -> dict:
    """Build a minimal frontier_q dict for one cell."""
    return {
        (task, scn, "mid_frontier"): {"median": mid, "stdev": 0.0, "n": 5},
        (task, scn, "low_frontier"): {"median": low, "stdev": 0.0, "n": 5},
    }


def _make_oss_q(task: str, scn: str, val: float, model: str = "ollama/test:7b") -> dict:
    return {
        (task, scn, "oss"): {"median": val, "stdev": 0.0, "model": model, "n": 5},
    }


# ---------------------------------------------------------------------------
# classify_call
# ---------------------------------------------------------------------------

class TestClassifyCall:
    """Tests for the per-call routing logic."""

    def test_tiered_routes_to_oss_when_both_clear(self):
        fq = _make_frontier_q("t", "s", mid=97.0, low=96.0)
        oq = _make_oss_q("t", "s", 96.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=95.0, t2_threshold=95.0, mode="tiered"
        )
        assert tier == 2
        assert weight == COST_WEIGHTS["oss"]
        assert quality >= 95.0

    def test_tiered_falls_back_to_low_frontier_when_oss_below_threshold(self):
        fq = _make_frontier_q("t", "s", mid=97.0, low=96.0)
        oq = _make_oss_q("t", "s", 80.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=95.0, t2_threshold=95.0, mode="tiered"
        )
        assert tier == 1
        assert label == "low_frontier"
        assert weight == COST_WEIGHTS["low_frontier"]

    def test_tiered_falls_back_to_mid_frontier_when_low_below_threshold(self):
        fq = _make_frontier_q("t", "s", mid=97.0, low=90.0)
        oq = _make_oss_q("t", "s", 80.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=95.0, t2_threshold=95.0, mode="tiered"
        )
        assert tier == 1
        assert label == "mid_frontier"
        assert weight == COST_WEIGHTS["mid_frontier"]

    def test_tiered_stays_on_top_frontier_when_all_below_threshold(self):
        fq = _make_frontier_q("t", "s", mid=85.0, low=80.0)
        oq = _make_oss_q("t", "s", 75.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=95.0, t2_threshold=95.0, mode="tiered"
        )
        assert tier == 0
        assert label == "top_frontier"
        assert weight == COST_WEIGHTS["top_frontier"]

    def test_frontier_only_never_picks_oss(self):
        fq = _make_frontier_q("t", "s", mid=80.0, low=97.0)
        oq = _make_oss_q("t", "s", 99.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=95.0, t2_threshold=95.0, mode="frontier_only"
        )
        assert tier != 2
        assert weight != COST_WEIGHTS["oss"]

    def test_oss_only_picks_oss_when_it_clears_threshold(self):
        fq = _make_frontier_q("t", "s", mid=99.0, low=99.0)
        oq = _make_oss_q("t", "s", 96.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=95.0, t2_threshold=95.0, mode="oss_only"
        )
        assert tier == 2
        assert weight == COST_WEIGHTS["oss"]

    def test_oss_only_falls_back_to_top_frontier_when_oss_below_threshold(self):
        fq = _make_frontier_q("t", "s", mid=99.0, low=99.0)
        oq = _make_oss_q("t", "s", 80.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=95.0, t2_threshold=95.0, mode="oss_only"
        )
        assert tier == 0
        assert weight == COST_WEIGHTS["top_frontier"]

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            classify_call("t", "s", {}, {}, 95.0, 95.0, mode="bogus")

    def test_oss_only_gates_on_t2_threshold_not_t1(self):
        # OSS delegation is a Tier-2 decision: an OSS score that clears
        # t2_threshold must delegate even when t1_threshold is stricter.
        fq = _make_frontier_q("t", "s", mid=99.0, low=99.0)
        oq = _make_oss_q("t", "s", 95.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=99.0, t2_threshold=90.0, mode="oss_only"
        )
        assert tier == 2
        assert weight == COST_WEIGHTS["oss"]

    def test_oss_only_respects_strict_t2_threshold(self):
        # Conversely, a lenient t1_threshold must NOT leak into the OSS gate.
        fq = _make_frontier_q("t", "s", mid=99.0, low=99.0)
        oq = _make_oss_q("t", "s", 95.0)
        tier, label, quality, weight = classify_call(
            "t", "s", fq, oq, t1_threshold=90.0, t2_threshold=99.0, mode="oss_only"
        )
        assert tier == 0
        assert label == "top_frontier"


# ---------------------------------------------------------------------------
# analyze_workflow
# ---------------------------------------------------------------------------

class TestAnalyzeWorkflow:
    """Tests for per-workflow cost/quality analysis."""

    def _make_perfect_data(self, task: str, scn: str):
        fq = _make_frontier_q(task, scn, mid=97.0, low=96.0)
        oq = _make_oss_q(task, scn, 96.0)
        return fq, oq

    def test_returns_all_three_modes(self):
        fq, oq = self._make_perfect_data("entity_extraction", "scn-01")
        calls = [("entity_extraction", "scn-01")]
        result = analyze_workflow(calls, "test", fq, oq)
        assert set(result.keys()) == {"tiered", "frontier_only", "oss_only"}

    def test_oss_only_has_highest_savings(self):
        fq = _make_frontier_q("entity_extraction", "scn-01", mid=96.0, low=96.0)
        oq = _make_oss_q("entity_extraction", "scn-01", 96.0)
        calls = [("entity_extraction", "scn-01")]
        r = analyze_workflow(calls, "test", fq, oq)
        # OSS cost weight = 0.0, so savings should be 100%
        assert r["oss_only"]["cost_saved_pct"] == pytest.approx(100.0)

    def test_frontier_only_no_oss_delegation(self):
        fq = _make_frontier_q("entity_extraction", "scn-01", mid=97.0, low=96.0)
        oq = _make_oss_q("entity_extraction", "scn-01", 99.0)
        calls = [("entity_extraction", "scn-01")]
        r = analyze_workflow(calls, "test", fq, oq)
        assert r["frontier_only"]["tier_counts"][2] == 0

    def test_min_slot_quality_reflects_worst_call(self):
        fq = {
            ("t1", "s", "low_frontier"): {"median": 97.0, "stdev": 0.0, "n": 5},
            ("t1", "s", "mid_frontier"): {"median": 97.0, "stdev": 0.0, "n": 5},
            ("t2", "s", "low_frontier"): {"median": 70.0, "stdev": 0.0, "n": 5},
            ("t2", "s", "mid_frontier"): {"median": 70.0, "stdev": 0.0, "n": 5},
        }
        oq = {
            ("t1", "s", "oss"): {"median": 96.0, "stdev": 0.0, "model": "ollama/x", "n": 5},
            ("t2", "s", "oss"): {"median": 65.0, "stdev": 0.0, "model": "ollama/x", "n": 5},
        }
        calls = [("t1", "s"), ("t2", "s")]
        tokens = {"t1": {"in": 100, "out": 50}, "t2": {"in": 100, "out": 50}}
        r = analyze_workflow(calls, "test", fq, oq, tokens_per_task=tokens)
        # In tiered mode, t2 stays on top_frontier (scores too low); quality = 100
        # In oss_only, t2 falls back to top_frontier → 100. t1 → OSS 96.
        assert r["tiered"]["min_slot_quality"] <= 100.0
        assert r["tiered"]["n_calls"] == 2

    def test_cost_saved_zero_when_all_on_top_frontier(self):
        # No data → everything falls back to top_frontier
        calls = [("entity_extraction", "scn-01")]
        r = analyze_workflow(calls, "test", {}, {})
        for mode in ("tiered", "frontier_only", "oss_only"):
            assert r[mode]["cost_saved_pct"] == pytest.approx(0.0)

    def test_delegated_quality_100_when_nothing_delegated(self):
        calls = [("entity_extraction", "scn-01")]
        r = analyze_workflow(calls, "test", {}, {})
        for mode in ("tiered", "frontier_only", "oss_only"):
            assert r[mode]["n_delegated"] == 0
            # When nothing delegated, delegated_quality_pct defaults to 100.
            assert r[mode]["delegated_quality_pct"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# render_dry_run_report
# ---------------------------------------------------------------------------

class TestRenderReport:
    """Tests that the Markdown report is well-formed."""

    def _simple_analyses(self):
        fq = _make_frontier_q("entity_extraction", "scn-01", mid=97.0, low=96.0)
        oq = _make_oss_q("entity_extraction", "scn-01", 96.0)
        calls = [("entity_extraction", "scn-01")]
        return analyze_workflow(calls, "test_wf", fq, oq), calls

    def test_report_contains_all_three_mode_rows(self):
        analyses, calls = self._simple_analyses()
        md = render_dry_run_report("test_wf", calls, analyses)
        assert "Tiered (quality + cost)" in md
        assert "Frontier-only (max quality)" in md
        assert "OSS-only (max savings)" in md

    def test_report_contains_recommendation_section(self):
        analyses, calls = self._simple_analyses()
        md = render_dry_run_report("test_wf", calls, analyses)
        assert "## Recommendation" in md

    def test_report_contains_blended_avg_caveat(self):
        analyses, calls = self._simple_analyses()
        md = render_dry_run_report("test_wf", calls, analyses)
        assert "rewards NOT delegating" in md

    def test_report_mentions_worst_slot(self):
        analyses, calls = self._simple_analyses()
        md = render_dry_run_report("test_wf", calls, analyses)
        assert "Worst slot" in md


# ---------------------------------------------------------------------------
# routing_table helpers
# ---------------------------------------------------------------------------

class TestAgg:
    def test_empty(self):
        assert _agg([]) == (0.0, 0.0, 0.0)

    def test_single(self):
        med, mn, sd = _agg([80.0])
        assert med == 80.0
        assert mn == 80.0
        assert sd == 0.0

    def test_multiple(self):
        vals = [90.0, 80.0, 95.0]
        med, mn, sd = _agg(vals)
        assert med == pytest.approx(statistics.median(vals), abs=0.1)
        assert mn == 80.0


class TestPick:
    def test_tiered_prefers_oss_when_all_clear(self):
        frontier = {
            "mid_frontier": {"quality_worst_scenario": 97.0},
            "low_frontier": {"quality_worst_scenario": 96.0},
        }
        oss = {"model": "ollama/x", "quality_worst_scenario": 96.0}
        result = _pick("tiered", frontier, oss, threshold=95.0)
        assert result["tier"] == 2
        assert result["cost_weight"] == COST_WEIGHTS["oss"]

    def test_frontier_only_never_returns_tier2(self):
        frontier = {
            "mid_frontier": {"quality_worst_scenario": 97.0},
            "low_frontier": {"quality_worst_scenario": 96.0},
        }
        oss = {"model": "ollama/x", "quality_worst_scenario": 99.0}
        result = _pick("frontier_only", frontier, oss, threshold=95.0)
        assert result["tier"] != 2

    def test_oss_only_returns_tier2_when_oss_clears(self):
        frontier = {}
        oss = {"model": "ollama/x", "quality_worst_scenario": 96.0}
        result = _pick("oss_only", frontier, oss, threshold=95.0)
        assert result["tier"] == 2

    def test_oss_only_fallback_when_oss_below_threshold(self):
        frontier = {}
        oss = {"model": "ollama/x", "quality_worst_scenario": 80.0}
        result = _pick("oss_only", frontier, oss, threshold=95.0)
        assert result["tier"] == 0

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            _pick("bad", {}, None, 95.0)


# ---------------------------------------------------------------------------
# build_routing_table (integration — uses example run dirs)
# ---------------------------------------------------------------------------

class TestBuildRoutingTable:
    """Integration test against the committed example data."""

    def test_builds_table_with_correct_slots(self):
        repo_root = Path(__file__).parent.parent.parent
        oss_dir      = repo_root / "examples" / "example-run-oss"
        frontier_dir = repo_root / "examples" / "example-run-frontier"

        table = build_routing_table(oss_dir, frontier_dir)

        assert "slots" in table
        assert "_README" in table
        # All 6 example tasks should appear.
        expected_tasks = {
            "entity_extraction", "relevance_triage", "sentiment_classification",
            "schema_extraction", "summary_synthesis", "document_qa",
        }
        assert expected_tasks.issubset(set(table["slots"].keys()))

    def test_each_slot_has_all_three_mode_picks(self):
        repo_root = Path(__file__).parent.parent.parent
        oss_dir      = repo_root / "examples" / "example-run-oss"
        frontier_dir = repo_root / "examples" / "example-run-frontier"

        table = build_routing_table(oss_dir, frontier_dir)

        for task_id, slot in table["slots"].items():
            picks = slot["picks_at_default_threshold"]
            assert set(picks.keys()) == {"tiered", "frontier_only", "oss_only"}, task_id
            for mode, pick in picks.items():
                assert "tier" in pick, f"{task_id}/{mode}"
                assert "cost_weight" in pick, f"{task_id}/{mode}"

    def test_table_is_json_serialisable(self):
        repo_root = Path(__file__).parent.parent.parent
        oss_dir      = repo_root / "examples" / "example-run-oss"
        frontier_dir = repo_root / "examples" / "example-run-frontier"

        table = build_routing_table(oss_dir, frontier_dir)
        serialised = json.dumps(table)
        assert json.loads(serialised) == table


# ---------------------------------------------------------------------------
# routing_table loaders — quality_median must be the true pooled median
# ---------------------------------------------------------------------------

def _write_synthetic_run_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Write OSS + frontier run dirs where mean(scenario medians) != pooled median.

    Per-sample scores:
        scn-01 -> [90, 90, 90]   (median 90)
        scn-02 -> [100, 100, 60] (median 100)

    mean of scenario medians = 95.0, but the pooled median of all six
    samples is 90.0 — the two aggregates are deliberately distinct so a
    mislabeled mean fails the assertions below.
    """
    per_scn = {"scn-01": [90.0, 90.0, 90.0], "scn-02": [100.0, 100.0, 60.0]}

    # --- OSS run dir (judge-batch.json + judge-scores.json) ---
    oss_dir = tmp_path / "run-oss"
    oss_dir.mkdir()
    items, oss_scores = [], []
    for scn_id, vals in per_scn.items():
        for i, v in enumerate(vals):
            item_id = f"{scn_id}-{i}"
            items.append({
                "item_id":      item_id,
                "task_id":      "task_a",
                "scenario_id":  scn_id,
                "candidate":    "ollama/test:7b",
                "candidate_output": f"answer {item_id}",
                "sample_count": 1,
            })
            oss_scores.append({
                "item_id":          item_id,
                "candidate_scores": {"mean_quality_score": v},
            })
    (oss_dir / "judge-batch.json").write_text(json.dumps({"items": items}))
    (oss_dir / "judge-scores.json").write_text(json.dumps(oss_scores))

    # --- Frontier run dir (same two files) ---
    frontier_dir = _write_run_dir(
        tmp_path / "run-frontier", "anthropic/claude-sonnet-4-6", per_scn
    )
    return oss_dir, frontier_dir


def _write_run_dir(run_dir: Path, model: str, per_scn: dict[str, list[float]]) -> Path:
    """One judged run folder: `{scenario: [a score for each answer]}` for one model."""
    run_dir.mkdir(parents=True)
    items, scores = [], []
    for scn_id, vals in per_scn.items():
        for i, v in enumerate(vals):
            item_id = f"{model}::task_a::{scn_id}::sample-{i}"
            items.append({
                "item_id": item_id, "task_id": "task_a", "scenario_id": scn_id,
                "candidate": model, "candidate_output": f"answer {scn_id}-{i}",
                "sample_count": 1,
            })
            scores.append({"item_id": item_id, "candidate_scores": {"mean_quality_score": v}})
    (run_dir / "judge-batch.json").write_text(json.dumps({"items": items}))
    (run_dir / "judge-scores.json").write_text(json.dumps(scores))
    return run_dir


def test_score_that_fits_no_scenario_is_left_out(tmp_path):
    """Such files get this far only with --skip-integrity."""
    run_dir = _write_run_dir(tmp_path / "oss", "ollama/m", {"s1": [90.0], "s2": [80.0]})
    batch = json.loads((run_dir / "judge-batch.json").read_text())
    scores = json.loads((run_dir / "judge-scores.json").read_text())
    del batch["items"][0]["scenario_id"]
    scores.append({**scores[1], "item_id": "ollama/m::task_a::s3::sample-0"})  # not in the batch
    (run_dir / "judge-batch.json").write_text(json.dumps(batch))
    (run_dir / "judge-scores.json").write_text(json.dumps(scores))
    assert dry_run.load_cells(run_dir) == {("task_a", "s2", "ollama/m"): [80.0]}


class TestQualityMedianIsPooledMedian:
    """quality_median must be the pooled per-sample median, never mean(scn medians)."""

    POOLED_MEDIAN = 90.0          # median of [60, 90, 90, 90, 100, 100]
    MEAN_OF_SCN_MEDIANS = 95.0    # mean of [90, 100] — the old, wrong value

    def test_oss_loader_reports_pooled_median(self, tmp_path):
        oss_dir, _ = _write_synthetic_run_dirs(tmp_path)
        result = load_oss_per_task(oss_dir)
        assert result["task_a"]["quality_median"] == pytest.approx(self.POOLED_MEDIAN)
        assert result["task_a"]["quality_median"] != pytest.approx(self.MEAN_OF_SCN_MEDIANS)
        # The worst-scenario gate is unaffected by the median fix.
        assert result["task_a"]["quality_worst_scenario"] == pytest.approx(90.0)

    def test_frontier_loader_reports_pooled_median(self, tmp_path):
        _, frontier_dir = _write_synthetic_run_dirs(tmp_path)
        result = load_frontier_per_task(frontier_dir)
        cell = result["task_a"]["mid_frontier"]
        assert cell["quality_median"] == pytest.approx(self.POOLED_MEDIAN)
        assert cell["quality_median"] != pytest.approx(self.MEAN_OF_SCN_MEDIANS)
        assert cell["quality_worst_scenario"] == pytest.approx(90.0)


# ---------------------------------------------------------------------------
# Savings must be the routing table's savings
# ---------------------------------------------------------------------------

MODES = ("tiered", "frontier_only", "oss_only")


def _write_run_dirs(tmp_path: Path, scores: dict[tuple[str, str, str], float]) -> tuple[Path, Path]:
    """Write one-sample run dirs from ``{(model, task, scenario): score}``."""
    oss_dir, frontier_dir = tmp_path / "oss", tmp_path / "frontier"
    oss_dir.mkdir(parents=True)
    frontier_dir.mkdir()
    items, oss_scores, frontier_scores = [], [], []
    for (model, task, scn), score in scores.items():
        item_id = f"{model}::{task}::{scn}::sample-0"
        row = {"item_id": item_id, "candidate_scores": {"mean_quality_score": score}}
        if model.startswith("ollama/"):
            items.append({
                "item_id": item_id, "task_id": task, "scenario_id": scn,
                "candidate": model, "sample_count": 1,
            })
            oss_scores.append(row)
        else:
            frontier_scores.append(row)
    (oss_dir / "judge-batch.json").write_text(json.dumps({"items": items}))
    (oss_dir / "judge-scores.json").write_text(json.dumps(oss_scores))
    (frontier_dir / "judge-scores.json").write_text(json.dumps(frontier_scores))
    return oss_dir, frontier_dir


class TestSavingsMatchRoutingTable:
    """The dry run may not claim a saving the routing table would not deliver.

    Regression: it used to pick a model for each call from that call's own
    score, which a live app cannot know, so its savings were far too high
    whenever a task's scenarios scored unevenly.
    """

    # One task, three scenarios. Each local model is excellent somewhere and
    # poor somewhere else, so neither is safe for the task. Haiku misses the
    # bar once. Sonnet always clears it, so the task belongs on Sonnet.
    UNEVEN = {
        ("ollama/a:8b", "task", "s1"): 99.0,
        ("ollama/a:8b", "task", "s2"): 98.0,
        ("ollama/a:8b", "task", "s3"): 70.0,
        ("ollama/b:4b", "task", "s1"): 60.0,
        ("ollama/b:4b", "task", "s2"): 60.0,
        ("ollama/b:4b", "task", "s3"): 97.0,
        ("anthropic/claude-haiku-4-5", "task", "s1"): 97.0,
        ("anthropic/claude-haiku-4-5", "task", "s2"): 97.0,
        ("anthropic/claude-haiku-4-5", "task", "s3"): 90.0,
        ("anthropic/claude-sonnet-4-6", "task", "s1"): 98.0,
        ("anthropic/claude-sonnet-4-6", "task", "s2"): 97.0,
        ("anthropic/claude-sonnet-4-6", "task", "s3"): 96.0,
    }
    CALLS = [("task", "s1"), ("task", "s2"), ("task", "s3")]

    def test_uneven_task_gets_one_model_that_is_safe_everywhere(self, tmp_path):
        oss_dir, frontier_dir = _write_run_dirs(tmp_path, self.UNEVEN)
        result = analyze_workflow(
            self.CALLS, "wf", load_frontier_quality(frontier_dir), load_oss_quality(oss_dir),
        )
        assert [r["model"] for r in result["tiered"]["rows"]] == ["mid_frontier"] * 3
        assert [r["quality_pct"] for r in result["tiered"]["rows"]] == [98.0, 97.0, 96.0]
        # Sonnet costs 60% of Opus; no local model is safe for the task.
        assert result["tiered"]["cost_saved_pct"] == pytest.approx(40.0)
        assert result["oss_only"]["cost_saved_pct"] == pytest.approx(0.0)

    def test_every_call_uses_the_routing_tables_pick(self, tmp_path):
        """Seeded random scores: same model and price as the table, every call and mode."""
        rng = random.Random(20261223)
        models = [
            "ollama/a:8b", "ollama/b:4b",
            "anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-4-6",
        ]
        calls = [(f"task-{t}", f"s{s}") for t in range(40) for s in range(3)]
        scores = {
            (m, task, scn): round(rng.uniform(93.0, 99.0), 2)
            for m in models for task, scn in calls
        }
        oss_dir, frontier_dir = _write_run_dirs(tmp_path, scores)
        slots = build_routing_table(oss_dir, frontier_dir)["slots"]
        result = analyze_workflow(
            calls, "wf", load_frontier_quality(frontier_dir), load_oss_quality(oss_dir),
        )
        tiers_seen = set()
        for mode in MODES:
            for row in result[mode]["rows"]:
                pick = slots[row["task"]]["picks_at_default_threshold"][mode]
                assert (row["tier"], row["model"], row["cost_weight"]) == (
                    pick["tier"], pick["model"], pick["cost_weight"],
                ), (mode, row["task"], row["scenario"])
                tiers_seen.add(row["tier"])
        assert tiers_seen == {0, 1, 2}, "scores no longer exercise every tier"

    def test_scenario_never_scored_for_the_pick_claims_no_saving(self):
        fq = _make_frontier_q("task", "s1", mid=97.0, low=97.0)
        calls = [("task", "s1"), ("task", "never-scored")]
        rows = analyze_workflow(calls, "wf", fq, {})["tiered"]["rows"]
        assert [r["model"] for r in rows] == ["low_frontier", "top_frontier"]

    def test_score_the_gate_rounds_up_does_not_contradict_the_recommendation(self, tmp_path):
        # The table gates on one decimal, so 94.96 passes a 95 bar as 95.0.
        scores = {("ollama/a:8b", "task", "s1"): 94.96}
        oss_dir, frontier_dir = _write_run_dirs(tmp_path, scores)
        calls = [("task", "s1")]
        analyses = analyze_workflow(calls, "wf", {}, load_oss_quality(oss_dir))
        assert analyses["tiered"]["rows"][0]["model"] == "ollama/a:8b"
        assert "**Mode `tiered`**" in render_dry_run_report("wf", calls, analyses)

    def test_best_local_model_wins_even_when_listed_last(self, tmp_path):
        oss_dir, _ = _write_run_dirs(tmp_path, {
            ("ollama/worse:4b", "task", "s1"): 96.0,
            ("ollama/best:8b", "task", "s1"): 98.0,
        })
        assert load_oss_quality(oss_dir)[("task", "s1", "oss")]["model"] == "ollama/best:8b"

    @pytest.mark.parametrize(
        "model,load,tier",
        [
            ("ollama/a:8b", load_oss_quality, "oss"),
            ("anthropic/claude-haiku-4-5", load_frontier_quality, "low_frontier"),
        ],
    )
    def test_a_score_shared_by_identical_answers_counts_once_per_answer(
        self, tmp_path, model, load, tier
    ):
        # Three identical answers were judged once (90); a fourth scored 100.
        def item(n, count):
            return {
                "item_id": f"{model}::task::s1::sample-{n}", "task_id": "task",
                "scenario_id": "s1", "candidate": model, "sample_count": count,
            }
        items = [item(0, 3), item(3, 1)]
        (tmp_path / "judge-batch.json").write_text(json.dumps({"items": items}))
        (tmp_path / "judge-scores.json").write_text(json.dumps([
            {"item_id": it["item_id"], "candidate_scores": {"mean_quality_score": q}}
            for it, q in zip(items, (90.0, 100.0))
        ]))
        cell = load(tmp_path)[("task", "s1", tier)]
        assert (cell["median"], cell["n"]) == (90.0, 4)

    def test_without_the_batch_the_id_says_how_many(self, tmp_path):
        """Regression: the second folder ignored it, so 4 x 90 and 1 x 100 made a
        median of 95."""
        cell_id = "anthropic/claude-haiku-4-5::task::s1"
        (tmp_path / "judge-scores.json").write_text(json.dumps([
            {"item_id": f"{cell_id}::group-of-4-s0", "candidate_scores": {"mean_quality_score": 90.0}},
            {"item_id": f"{cell_id}::sample-4", "candidate_scores": {"mean_quality_score": 100.0}},
        ]))
        cell = load_frontier_quality(tmp_path)[("task", "s1", "low_frontier")]
        assert (cell["median"], cell["n"]) == (90.0, 5)
        row = load_frontier_per_task(tmp_path)["task"]["low_frontier"]
        assert (row["quality_median"], row["quality_worst_scenario"]) == (90.0, 90.0)


class TestPrices:
    """Savings are only as good as the prices under them."""

    def test_output_tokens_cost_more_than_input_tokens(self):
        # Opus lists at $5 in / $25 out, so the call kept on Opus costs
        # 1000 x 5 = 5000 and the one moved to Haiku would cost 1000 x 25 =
        # 25000 on Opus and 5000 on Haiku. Saved: 20000 of 30000.
        fq = {
            **_make_frontier_q("reads", "s", mid=50.0, low=50.0),
            **_make_frontier_q("writes", "s", mid=50.0, low=97.0),
        }
        tokens = {"reads": {"in": 1000, "out": 0}, "writes": {"in": 0, "out": 1000}}
        result = analyze_workflow(
            [("reads", "s"), ("writes", "s")], "wf", fq, {}, tokens_per_task=tokens,
        )
        assert result["tiered"]["cost_saved_pct"] == pytest.approx(100 * 20 / 30)

    def test_replaced_prices_apply_to_input_and_output_separately(self, monkeypatch):
        # A provider whose small model is cheap to read but dear to write:
        # 1000 in + 1000 out costs 1 + 20 = 21 there and 5 + 25 = 30 on top.
        monkeypatch.setitem(dry_run.TIER_PRICES_USD_PER_1M, "low_frontier", (1.0, 20.0))
        fq = _make_frontier_q("task", "s", mid=50.0, low=97.0)
        result = analyze_workflow(
            [("task", "s")], "wf", fq, {}, tokens_per_task={"task": {"in": 1000, "out": 1000}},
        )
        assert result["tiered"]["cost_saved_pct"] == pytest.approx(100 * 9 / 30)

    def test_audit_price_lists_agree_with_the_dry_run(self):
        """Three copies of the price list; a wrong one overstates every saving."""
        root = Path(__file__).parent.parent.parent
        example = yaml.safe_load((root / "data" / "audit.example.yaml").read_text())["pricing"]
        lists = {
            "defaults": {
                e.model: (e.input_usd_per_1m, e.output_usd_per_1m) for e in _DEFAULT_PRICING_ENTRIES
            },
            "example": {
                e["model"]: (e["input_usd_per_1m"], e["output_usd_per_1m"]) for e in example["entries"]
            },
        }
        tier_of = {
            "anthropic/claude-opus-4-7": "top_frontier", "frontier-top": "top_frontier",
            "anthropic/claude-sonnet-4-6": "mid_frontier",
            "anthropic/claude-haiku-4-5": "low_frontier",
        }
        for name, prices in lists.items():
            hosted = {m: p for m, p in prices.items() if not m.startswith("ollama/")}
            assert hosted, name
            for model, price in hosted.items():
                assert price == dry_run.TIER_PRICES_USD_PER_1M[tier_of[model]], (name, model)


class TestReadmeExample:
    """README says its sample table holds the numbers the quickstart command prints."""

    def test_readme_table_is_what_the_quickstart_prints(self, capsys):
        repo_root = Path(__file__).parent.parent.parent
        cli_main([
            "dry-run",
            str(repo_root / "examples" / "example-run-oss"),
            str(repo_root / "examples" / "example-run-frontier"),
            "--workflow", "ingest_pipeline",
        ])
        printed = _mode_rows(capsys.readouterr().out)
        readme = _mode_rows((repo_root / "README.md").read_text(encoding="utf-8"))
        assert set(readme) == set(printed)
        for mode, cells in readme.items():
            # The report has one more column than the README shows (blended avg).
            assert cells == printed[mode][:3] + printed[mode][4:], mode


def _mode_rows(markdown: str) -> dict[str, list[str]]:
    """``{mode: [cells]}`` for the three rows of a headline comparison table."""
    rows = {}
    for line in markdown.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[0].split(" (")[0] in ("Tiered", "Frontier-only", "OSS-only"):
            rows[cells[0]] = cells[1:]
    assert len(rows) == 3, "expected one row per mode"
    return rows


# ---------------------------------------------------------------------------
# CLI guards — missing/empty run dirs must exit 1, not report confidently
# ---------------------------------------------------------------------------

class TestCliNoQualityData:
    """Both commands must fail loudly when there is no quality data to load."""

    ERROR_SNIPPET = "Error: no quality data found in"

    def _assert_exits_1(self, argv: list[str], capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            cli_main(argv)
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert self.ERROR_SNIPPET in err
        assert "judge-scores.json" in err

    def test_dry_run_missing_dirs_exit_1(self, tmp_path, capsys):
        self._assert_exits_1(
            ["dry-run", str(tmp_path / "no-oss"), str(tmp_path / "no-frontier")],
            capsys,
        )

    def test_dry_run_empty_dirs_exit_1(self, tmp_path, capsys):
        oss_dir = tmp_path / "oss"
        frontier_dir = tmp_path / "frontier"
        oss_dir.mkdir()
        frontier_dir.mkdir()
        self._assert_exits_1(["dry-run", str(oss_dir), str(frontier_dir)], capsys)

    def test_build_table_missing_dirs_exit_1(self, tmp_path, capsys):
        out = tmp_path / "routing-tiered.json"
        self._assert_exits_1(
            [
                "build-table",
                str(tmp_path / "no-oss"), str(tmp_path / "no-frontier"),
                "--out", str(out),
            ],
            capsys,
        )
        assert not out.exists()

    def test_build_table_empty_dirs_exit_1(self, tmp_path, capsys):
        oss_dir = tmp_path / "oss"
        frontier_dir = tmp_path / "frontier"
        oss_dir.mkdir()
        frontier_dir.mkdir()
        out = tmp_path / "routing-tiered.json"
        self._assert_exits_1(
            ["build-table", str(oss_dir), str(frontier_dir), "--out", str(out)],
            capsys,
        )
        assert not out.exists()

    def test_commands_still_succeed_with_real_data(self, tmp_path, capsys):
        oss_dir, frontier_dir = _write_synthetic_run_dirs(tmp_path)
        out = tmp_path / "routing-tiered.json"
        cli_main(["build-table", str(oss_dir), str(frontier_dir), "--out", str(out)])
        assert out.exists()


# ---------------------------------------------------------------------------
# CLI gate — the same score-integrity check as `finalize`, on both folders
# ---------------------------------------------------------------------------

HONEST = {f"scn-{k}": [96.0, 98.0] for k in range(6)}
STAMPED = {f"scn-{k}": [97.0, 97.0] for k in range(6)}  # other answers, same score


@pytest.mark.parametrize("command", ["dry-run", "build-table"])
class TestCliScoreIntegrityGate:
    """Regression: both commands took copied scores and skipped answers at face value."""

    def _dirs(self, tmp_path, *, oss=HONEST, frontier=HONEST) -> dict[str, Path]:
        return {
            "oss": _write_run_dir(tmp_path / "run-oss", "ollama/test:7b", oss),
            "frontier": _write_run_dir(
                tmp_path / "run-frontier", "anthropic/claude-haiku-4-5", frontier
            ),
        }

    def _run(self, command, dirs, tmp_path, *flags) -> tuple[int, bool]:
        """(exit code, whether the command wrote its result)."""
        out = tmp_path / "result"
        try:
            cli_main([command, str(dirs["oss"]), str(dirs["frontier"]), "--out", str(out), *flags])
            code = 0
        except SystemExit as e:
            code = e.code
        return code, out.exists()

    def test_honest_scores_pass(self, command, tmp_path):
        assert self._run(command, self._dirs(tmp_path), tmp_path) == (0, True)

    @pytest.mark.parametrize("folder", ["oss", "frontier"])
    def test_copied_scores_are_refused(self, command, folder, tmp_path, capsys):
        dirs = self._dirs(tmp_path, **{folder: STAMPED})
        assert self._run(command, dirs, tmp_path) == (3, False)
        err = capsys.readouterr().err
        assert "STAMPED" in err
        assert f"run-{folder}" in err

    @pytest.mark.parametrize("folder", ["oss", "frontier"])
    def test_skipped_answer_is_refused_even_with_the_override(
        self, command, folder, tmp_path, capsys
    ):
        dirs = self._dirs(tmp_path)
        scores = json.loads((dirs[folder] / "judge-scores.json").read_text())
        skipped = scores.pop()["item_id"]
        (dirs[folder] / "judge-scores.json").write_text(json.dumps(scores))
        assert self._run(command, dirs, tmp_path) == (3, False)
        assert skipped in capsys.readouterr().err
        assert self._run(command, dirs, tmp_path, "--allow-stamped-scores") == (3, False)

    @pytest.mark.parametrize("folder", ["oss", "frontier"])
    def test_scores_without_their_answers_are_refused(self, command, folder, tmp_path, capsys):
        dirs = self._dirs(tmp_path)
        (dirs[folder] / "judge-batch.json").unlink()
        assert self._run(command, dirs, tmp_path) == (3, False)
        assert f": judge-batch.json missing in {dirs[folder]}" in capsys.readouterr().err

    @pytest.mark.parametrize("folder", ["oss", "frontier"])
    def test_answers_without_any_scores_are_refused(self, command, folder, tmp_path, capsys):
        """Regression: one skipped answer stopped the command, all of them did not."""
        dirs = self._dirs(tmp_path)
        (dirs[folder] / "judge-scores.json").unlink()
        assert self._run(command, dirs, tmp_path) == (3, False)
        assert f": judge-scores.json missing in {dirs[folder]}" in capsys.readouterr().err

    def test_human_can_confirm_equal_scores(self, command, tmp_path, capsys):
        dirs = self._dirs(tmp_path, frontier=STAMPED)
        assert self._run(command, dirs, tmp_path, "--allow-stamped-scores") == (0, True)
        assert "OVERRIDDEN" in capsys.readouterr().err

    def test_skip_integrity_goes_on_with_a_warning(self, command, tmp_path, capsys):
        dirs = self._dirs(tmp_path)
        (dirs["frontier"] / "judge-batch.json").unlink()
        scores = json.loads((dirs["oss"] / "judge-scores.json").read_text())
        scores[0]["candidate_scores"]["mean_quality_score"] = "n/a"
        (dirs["oss"] / "judge-scores.json").write_text(json.dumps(scores))
        assert self._run(command, dirs, tmp_path, "--skip-integrity") == (0, True)
        assert "WARNING: --skip-integrity" in capsys.readouterr().err

    def test_empty_folder_counts_as_not_evaluated(self, command, tmp_path, capsys):
        dirs = self._dirs(tmp_path)
        for name in ("judge-batch.json", "judge-scores.json"):
            (dirs["frontier"] / name).unlink()
        assert self._run(command, dirs, tmp_path) == (0, True)
        assert f"NOTE: {dirs['frontier']} has no judge-batch.json" in capsys.readouterr().err

    @pytest.mark.parametrize("folder", ["oss", "frontier"])
    def test_run_that_was_never_judged_is_refused(self, command, folder, tmp_path, capsys):
        """The runner's folder holds answers, so it is more than "not evaluated"."""
        dirs = self._dirs(tmp_path)
        for name in ("judge-batch.json", "judge-scores.json"):
            (dirs[folder] / name).unlink()
        (dirs[folder] / "manifest.json").write_text("{}")
        assert self._run(command, dirs, tmp_path) == (3, False)
        assert "judge-batch.json and judge-scores.json missing" in capsys.readouterr().err

    def test_check_of_each_folder_is_on_screen(self, command, tmp_path, capsys):
        """With few answers the check can't look for copied scores. Say so."""
        dirs = self._dirs(tmp_path, frontier={"s1": [90.0, 95.0]})
        assert self._run(command, dirs, tmp_path) == (0, True)
        err = capsys.readouterr().err
        assert f"{dirs['oss']}: [score-integrity] PASS" in err
        line = next(line for line in err.splitlines() if line.startswith(str(dirs["frontier"])))
        assert "not checked for copied scores" in line

    def test_one_model_with_copied_scores_is_refused(self, command, tmp_path, capsys):
        """The second folder usually holds two models. Together they stay below the limit."""
        dirs = self._dirs(tmp_path)
        other = _write_run_dir(tmp_path / "other", "anthropic/claude-sonnet-4-6", STAMPED)
        for name in ("judge-batch.json", "judge-scores.json"):
            here, more = (json.loads((d / name).read_text()) for d in (dirs["frontier"], other))
            if name == "judge-batch.json":
                here["items"] += more["items"]
            else:
                here += more
            (dirs["frontier"] / name).write_text(json.dumps(here))
        assert self._run(command, dirs, tmp_path) == (3, False)
        assert "claude-sonnet-4-6" in capsys.readouterr().err

    def test_answers_given_as_json_pass(self, command, tmp_path):
        """Regression in this gate's first version: a traceback, and no table."""
        dirs = self._dirs(tmp_path)
        batch = json.loads((dirs["frontier"] / "judge-batch.json").read_text())
        for item in batch["items"]:
            item["candidate_output"] = {"answer": item["candidate_output"]}
        (dirs["frontier"] / "judge-batch.json").write_text(json.dumps(batch))
        assert self._run(command, dirs, tmp_path) == (0, True)

    @pytest.mark.parametrize(
        "folder,model",
        [
            ("oss", "openai/some-model"),
            ("frontier", "openai/some-model"),
            ("frontier", "ollama/haiku-distill:7b"),  # local, whatever its name says
        ],
    )
    def test_models_that_are_left_out_are_named(self, command, folder, model, tmp_path, capsys):
        """Regression: any hosted model but Sonnet and Haiku vanished silently."""
        dirs = self._dirs(tmp_path)
        assert self._run(command, dirs, tmp_path) == (0, True)
        assert "left out" not in capsys.readouterr().err

        dirs[folder] = _write_run_dir(tmp_path / "other", model, HONEST)
        assert self._run(command, dirs, tmp_path) == (0, True)
        assert f"left out {model} from {dirs[folder]}" in capsys.readouterr().err

    def test_swapped_folders_get_a_hint(self, command, tmp_path, capsys):
        dirs = self._dirs(tmp_path)
        swapped = {"oss": dirs["frontier"], "frontier": dirs["oss"]}
        assert self._run(command, swapped, tmp_path) == (1, False)
        assert "ollama/ models in the first folder" in capsys.readouterr().err


class TestSecondFolderIsReadFromItsBatch:
    """Regression: model, task and scenario were cut out of the item_id. A folder made
    by hand with other ids passed the gate, and then its scores vanished, the bad ones too."""

    @pytest.fixture
    def run_dir(self, tmp_path) -> Path:
        run_dir = _write_run_dir(
            tmp_path / "run", "anthropic/claude-haiku-4-5", {"s1": [97.0], "s2": [41.0]}
        )
        for name in ("judge-batch.json", "judge-scores.json"):
            text = (run_dir / name).read_text()
            (run_dir / name).write_text(text.replace("anthropic/claude-haiku-4-5::task_a::", "q-"))
        return run_dir

    def test_routing_table_sees_the_bad_scenario(self, run_dir):
        row = load_frontier_per_task(run_dir)["task_a"]["low_frontier"]
        assert row["quality_worst_scenario"] == 41.0

    def test_dry_run_sees_the_bad_scenario(self, run_dir):
        cells = load_frontier_quality(run_dir)
        assert cells[("task_a", "s2", "low_frontier")]["median"] == 41.0


# ---------------------------------------------------------------------------
# Package docstring — Quickstart import lines must actually work
# ---------------------------------------------------------------------------

class TestQuickstartDocstring:
    def test_quickstart_imports_execute(self):
        import orchestrator.tiered as tiered_pkg

        import_lines = [
            line.strip()
            for line in (tiered_pkg.__doc__ or "").splitlines()
            if line.strip().startswith("from orchestrator")
        ]
        assert import_lines, "Quickstart docstring should contain import examples"
        for line in import_lines:
            exec(line, {})  # raises ImportError if the docstring lies
