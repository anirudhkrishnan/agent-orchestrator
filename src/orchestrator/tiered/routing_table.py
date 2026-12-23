"""Generate routing-tiered.json — machine-readable tiered routing table.

For each task slot, records per-tier quality metrics and per-mode picks at a
configurable threshold.  The per-mode picks use the WORST-scenario quality as
the gate (downside-risk, not average) — so a slot that scores 97% on four
scenarios but 82% on one will be gated by the 82%.

Output shape::

    {
      "_README": "...",
      "_generated_default_threshold_pct": 95.0,
      "slots": {
        "<task_id>": {
          "top_frontier": {"quality_median": 100.0, "note": "reference"},
          "mid_frontier": {"quality_median": float, "quality_worst_scenario": float, "stdev": float},
          "low_frontier": {"quality_median": float, "quality_worst_scenario": float, "stdev": float},
          "oss": {"model": str, "quality_median": float, "quality_worst_scenario": float, "stdev": float},
          "picks_at_default_threshold": {
            "tiered":        {"tier": int, "model": str, "gate_quality_worst_scenario": float, "cost_weight": float},
            "frontier_only": {...},
            "oss_only":      {...},
          }
        }
      }
    }
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .dry_run import (
    COST_WEIGHTS,
    SENTINEL_HUMAN,
    _model_tier_label,
    best_oss_candidates,
    load_oss_cells,
    pick_tier,
    worst_scenario,
)

DEFAULT_THRESHOLD: float = 95.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _agg(values: list[float]) -> tuple[float, float, float]:
    """Return (median, min, pstdev) for a list of per-sample quality scores."""
    if not values:
        return (0.0, 0.0, 0.0)
    return (
        round(statistics.median(values), 1),
        round(min(values), 1),
        round(statistics.pstdev(values) if len(values) > 1 else 0.0, 1),
    )


def load_oss_per_task(
    oss_run_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Per task: best OSS candidate by median quality, with worst-scenario gate.

    Returns::

        { task_id: {"model": str, "quality_median": float,
                    "quality_worst_scenario": float, "stdev": float} }
    """
    cells = load_oss_cells(oss_run_dir)
    result: dict[str, dict[str, Any]] = {}
    for task_id, best_cand in best_oss_candidates(cells).items():
        per_scenario = [
            vals for (task, _scn, cand), vals in cells.items()
            if task == task_id and cand == best_cand
        ]
        med, _, sd = _agg([v for vals in per_scenario for v in vals])
        result[task_id] = {
            "model":                  best_cand,
            # True pooled sample median — NOT the mean of per-scenario medians
            # (that mean is only the candidate-selection criterion).
            "quality_median":         med,
            "quality_worst_scenario": worst_scenario([statistics.median(v) for v in per_scenario]),
            "stdev":                  sd,
        }
    return result


def load_frontier_per_task(
    frontier_run_dir: Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per task: aggregated quality for mid/low-frontier models.

    Returns::

        { task_id: {
            "mid_frontier": {"quality_median": float, "quality_worst_scenario": float, "stdev": float},
            "low_frontier": {...},
          }
        }
    """
    scores_path = frontier_run_dir / "judge-scores.json"
    if not scores_path.exists():
        return {}
    scores = json.loads(scores_path.read_text())

    # (task, scn, label) -> [quality samples]
    cell: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for s in scores:
        parts = s["item_id"].split("::")
        if len(parts) < 3:
            continue
        model_id, task_id, scenario_id = parts[0], parts[1], parts[2]
        label = _model_tier_label(model_id)
        if label not in ("mid_frontier", "low_frontier"):
            continue
        cq = s.get("candidate_scores", {}).get("mean_quality_score")
        if cq is None:
            cq = s.get("mean_quality_score")
        if cq is not None:
            cell[(task_id, scenario_id, label)].append(float(cq))

    # Per task, per label: pool of all samples + per-scenario medians
    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"scn_medians": [], "pool": []})
    )
    for (task_id, scn_id, label), vals in cell.items():
        by_task[task_id][label]["scn_medians"].append(statistics.median(vals))
        by_task[task_id][label]["pool"].extend(vals)

    result: dict[str, dict[str, dict[str, Any]]] = {}
    for task_id, labels in by_task.items():
        result[task_id] = {}
        for label, d in labels.items():
            med, _, sd = _agg(d["pool"])
            result[task_id][label] = {
                # True pooled sample median — NOT a mean of per-scenario medians.
                "quality_median":         med,
                "quality_worst_scenario": worst_scenario(d["scn_medians"]),
                "stdev":                  sd,
            }
    return result


# ---------------------------------------------------------------------------
# Tier pick logic (worst-scenario gate)
# ---------------------------------------------------------------------------

def _pick(
    mode: str,
    frontier: dict[str, dict[str, Any]],  # label -> {quality_median, quality_worst_scenario, ...}
    oss: dict[str, Any] | None,
    threshold: float,
) -> dict[str, Any]:
    """Return the tier pick for a single task slot under a given mode.

    Gate uses WORST-scenario quality (downside risk).  The rule itself is
    :func:`~orchestrator.tiered.dry_run.pick_tier`, shared with the dry run so
    that its savings are this table's savings.
    """
    def worst(row: dict[str, Any] | None) -> float:
        return (row or {}).get("quality_worst_scenario", 0.0)

    tier, model, gate_quality, cost_weight = pick_tier(
        mode,
        low_q=worst(frontier.get("low_frontier")),
        mid_q=worst(frontier.get("mid_frontier")),
        oss_q=worst(oss),
        oss_model=(oss or {}).get("model", SENTINEL_HUMAN),
        t1_threshold=threshold,
        t2_threshold=threshold,
    )
    return {
        "tier":                        tier,
        "model":                       model,
        "gate_quality_worst_scenario": gate_quality,
        "cost_weight":                 cost_weight,
    }


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------

def build_routing_table(
    oss_run_dir: Path,
    frontier_run_dir: Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Build the routing table dict (not written to disk — caller decides path).

    Args:
        oss_run_dir: Path to the OSS bake-off run dir.
        frontier_run_dir: Path to the frontier bake-off run dir.
        threshold: Quality gate (0-100). Defaults to 95.

    Returns:
        The full routing table dict (serialise with json.dumps).
    """
    oss      = load_oss_per_task(oss_run_dir)
    frontier = load_frontier_per_task(frontier_run_dir)
    all_tasks = sorted(set(oss) | set(frontier))

    slots: dict[str, Any] = {}
    for task_id in all_tasks:
        fr  = frontier.get(task_id, {})
        os_ = oss.get(task_id)
        picks: dict[str, Any] = {}
        for mode in ("tiered", "frontier_only", "oss_only"):
            picks[mode] = _pick(mode, fr, os_, threshold)

        slots[task_id] = {
            "top_frontier": {
                "quality_median": 100.0,
                "note": "reference (judge / baseline tier)",
            },
            "mid_frontier": fr.get("mid_frontier", {"quality_median": None, "note": "not evaluated"}),
            "low_frontier": fr.get("low_frontier", {"quality_median": None, "note": "not evaluated"}),
            "oss": os_ or {"model": None, "note": "not evaluated"},
            "picks_at_default_threshold": picks,
        }

    table: dict[str, Any] = {
        "_README": (
            "Machine-readable TIERED routing table. Generated by "
            "orchestrator.tiered.routing_table from OSS + frontier bake-off runs. "
            "Gate uses WORST-scenario quality (downside risk), not average. "
            "Threshold is configurable via --threshold; "
            f"default {threshold}%. "
            "Cost weights (output price relative to the top tier): "
            + ", ".join(f"{tier} {weight:g}" for tier, weight in COST_WEIGHTS.items())
            + ". "
            "A task that no cheaper model does safely stays on top_frontier."
        ),
        "_generated_default_threshold_pct": threshold,
        "slots": slots,
    }
    return table
