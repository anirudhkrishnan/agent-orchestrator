"""Score-integrity gate — detect skipped answers and "stamped" (recycled) scores.

Why this exists
---------------
A score nobody gave is invisible further on. If the judge skips a bad answer,
the answer drops out of the median and its model looks better than it is. So
the first invariant is **every answer has exactly one score of its own**.

N=5 sampling only helps if every sample is actually judged. A judge step can
take a shortcut: score one sample, then copy that score onto the other four.
Distinct outputs then get identical scores, and the per-cell variance (the
whole point of N=5) is zero by construction. The entry count and the schema
check still pass, so nothing else would catch it.

So the second invariant is **score variance must track output variance** — if
genuinely distinct candidate outputs systematically receive identical scores, the
scores were stamped, not judged.

How it works
------------
Answers and scores are matched by `item_id`. An answer without a usable score, a
gold answer without one, or an id that fits no single answer → FAIL. Gold answers
are all or nothing: `% of judge` over some of the scenarios is skewed. Gold scores
that only repeat the score of the answer next to them → FAIL too.

Then, for each (candidate, task, scenario) CELL:
  - Collect (candidate_output, mean_quality_score) for every judged item.
  - A cell is "multi-output" if it contains >= 2 DISTINCT output strings.
    (Deterministic tasks dedup to one output per cell → single-output → excluded,
    so they never false-positive.)
  - A multi-output cell is "zero-variance" if all its scores are identical.

Verdict, for the run as a whole and for each model in it:
  - frac = zero_variance_multi_output_cells / multi_output_cells
  - If there are enough multi-output cells to be meaningful
    (>= min_multi_output_cells) AND frac > zero_variance_fail_frac → FAIL.

Genuine judging produces *some* zero-variance cells (two outputs can both
legitimately earn 100), so this is a fraction, not a per-cell hard fail.
Stamping produces frac ≈ 1.0; honest judging is well below the default 0.7
threshold.

Pure module: no I/O. Callers (CLI `finalize`) read the files and pass dicts.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field


_CELL_FIELDS = ("candidate", "task_id", "scenario_id")


@dataclass
class SuspiciousCell:
    """A multi-output cell whose distinct outputs all got the identical score."""

    candidate: str
    task_id: str
    scenario_id: str
    n_distinct_outputs: int
    score: float


@dataclass
class EmptyScoredCell:
    """A cell containing an empty/whitespace output that got a non-zero score.

    The thinking-mode failure (a reasoning model emits only hidden think-tokens →
    empty user-facing output) dedups to a SINGLE distinct output, so it slips
    past the variance check. If such an empty output is scored as real quality,
    the bake-off credits a model for producing nothing. Detected per item: a
    cell that mixes real outputs with an empty-scored-nonzero sample is still
    flagged."""

    candidate: str
    task_id: str
    scenario_id: str
    score: float


@dataclass
class ScoreIntegrityReport:
    """Result of the integrity check.

    `passed` is False when a score is missing, when scores look copied, or when
    an empty output was scored as real. `finalize` treats passed=False as a hard
    error. A human can override the last two, but not `complete=False`: no
    reading of the run supplies a score that nobody gave.
    """

    passed: bool
    complete: bool
    multi_output_cells: int
    zero_variance_cells: int
    zero_variance_fraction: float
    threshold: float
    min_multi_output_cells: int
    suspicious_cells: list[SuspiciousCell] = field(default_factory=list)
    empty_scored_cells: list[EmptyScoredCell] = field(default_factory=list)
    unscored_items: list[str] = field(default_factory=list)
    """item_ids of answers without a usable score."""
    unscored_baselines: list[str] = field(default_factory=list)
    """item_ids without a usable score for the gold answer."""
    unmatched_ids: list[str] = field(default_factory=list)
    """item_ids that fit no single answer: not in the batch, used twice, or not text."""
    incomplete_items: list[str] = field(default_factory=list)
    """Batch items that lack a field, each with the names of what it lacks."""
    stamped: bool = False
    stamped_models: list[str] = field(default_factory=list)
    """Models over the limit on their own. May be empty although `stamped` is True."""
    gold_copied: bool = False
    note: str = ""

    def summary(self) -> str:
        if self.passed:
            verdict = "PASS"
        else:
            reasons = []
            if self.incomplete_items:
                reasons.append(f"{len(self.incomplete_items)} item(s) that lack a field")
            if self.unscored_items:
                reasons.append(f"{len(self.unscored_items)} answer(s) without a score")
            if self.unscored_baselines:
                reasons.append(f"{len(self.unscored_baselines)} gold answer(s) without a score")
            if self.unmatched_ids:
                reasons.append(f"{len(self.unmatched_ids)} item_id(s) that fit no single answer")
            if self.stamped:
                reasons.append(f"STAMPED scores ({first_few(self.stamped_models) or 'over all models'})")
            if self.gold_copied:
                reasons.append("copied gold scores")
            if self.empty_scored_cells:
                reasons.append(f"{len(self.empty_scored_cells)} empty-output cell(s) scored as real")
            verdict = "FAIL — " + ("; ".join(reasons) or "no answers in the batch")
        if self.multi_output_cells < self.min_multi_output_cells:
            copies = (
                f"not checked for copied scores (only {self.multi_output_cells} cells with "
                f"different answers, needs {self.min_multi_output_cells})"
            )
        else:
            copies = (
                f"{self.zero_variance_cells}/{self.multi_output_cells} multi-output "
                f"cells zero-variance ({self.zero_variance_fraction:.0%}; fail above "
                f"{self.threshold:.0%})"
            )
        return (
            f"[score-integrity] {verdict}: {copies}; "
            f"{len(self.empty_scored_cells)} empty-scored cell(s)."
        )


def cell_key(item: dict) -> tuple[str, str, str] | None:
    """(candidate, task_id, scenario_id) of a batch item, or None if it lacks one.

    Only a record without any of the three is read from its item_id.
    """
    cell = [item.get(name) for name in _CELL_FIELDS]
    if all(value in (None, "") for value in cell):
        cell = str(item.get("item_id")).split("::")[:3]
    if len(cell) < 3 or any(value in (None, "") for value in cell):
        return None
    model, task_id, scenario_id = map(str, cell)
    return model, task_id, scenario_id


def _missing_fields(item: dict) -> list[str]:
    """What a batch item lacks to be checked and counted."""
    missing = []
    if cell_key(item) is None:
        missing = [name for name in _CELL_FIELDS if item.get(name) in (None, "")]
    if "candidate_output" not in item:
        missing.append("candidate_output")
    if not isinstance(item.get("sample_count") or 1, int):
        missing.append("sample_count as a whole number")
    return missing


def as_text(answer: object) -> str:
    """An answer as text. A file made by hand may also hold JSON, a number or null."""
    if answer is None:
        return ""
    return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)


def usable_score(value: object) -> float | None:
    """A judge's score as a number from 0 to 100, or None if `value` isn't one.

    An empty field, "n/a", NaN or -1 all mean that nobody scored the answer. The
    range check rounds, because float weights can add up to 100.00000000000001.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return score if 0 <= round(score, 2) <= 100 else None


def _mean_quality(scores: object) -> float | None:
    """The usable score in a `{"mean_quality_score": ...}` object, if any.

    The tag `judge_error` marks a placeholder: the judge failed on this one.
    """
    if not isinstance(scores, dict) or scores.get("judge_error"):
        return None
    return usable_score(scores.get("mean_quality_score"))


def answer_score(entry: dict) -> float | None:
    """The usable score that a judge-scores entry gives its answer, if any.

    v2 nests it under `candidate_scores`; v1 carries `mean_quality_score` flat at
    the top level. Both count, so a v1 file isn't misread as unscored.
    """
    if entry.get("judge_error"):
        return None
    return _mean_quality(entry["candidate_scores"] if "candidate_scores" in entry else entry)


def gold_score(entry: dict) -> float | None:
    """The usable score that a judge-scores entry gives the gold answer, if any."""
    return _mean_quality(entry.get("baseline_scores"))


def first_few(ids: list[str]) -> str:
    """The first ten ids, and how many more there are."""
    more = f" and {len(ids) - 10} more" if len(ids) > 10 else ""
    return ", ".join(ids[:10]) + more


def check_score_integrity(
    batch_items: list[dict],
    scores: list[dict],
    *,
    zero_variance_fail_frac: float = 0.7,
    min_multi_output_cells: int = 5,
) -> ScoreIntegrityReport:
    """Assert that every answer has one score, and score variance tracks output variance.

    Args:
        batch_items: judge-batch `items[]` (need item_id + candidate_output +
            candidate/task_id/scenario_id). If any item has a gold answer
            (`baseline_output`), every item needs one, and a score for it.
        scores: judge-scores entries. Need item_id plus a quality score in
            either the v2 shape (`candidate_scores.mean_quality_score`) or the
            v1 flat shape (top-level `mean_quality_score`). An entry tagged
            `judge_error` holds a placeholder, not a score.
        zero_variance_fail_frac: fraction of multi-output cells allowed to be
            zero-variance, over all models and per model, before the scores are
            judged stamped. Default 0.7.
        min_multi_output_cells: don't fire below this many multi-output cells —
            too little signal (e.g. an all-deterministic task set).

    Returns:
        ScoreIntegrityReport. `passed=False` ⇒ a score is missing, scores look
        copied, or an empty output was scored as real; `note` says which.
    """
    unmatched: list[str] = []
    incomplete: list[str] = []
    output_by_id: dict[str, str] = {}
    cell_by_id: dict[str, tuple[str, str, str]] = {}
    has_gold: set[str] = set()
    for it in batch_items:
        iid = it.get("item_id") if isinstance(it, dict) else None
        if not isinstance(iid, str) or iid in output_by_id:
            unmatched.append(str(iid))
            continue
        output_by_id[iid] = as_text(it.get("candidate_output"))
        if as_text(it.get("baseline_output")).strip():
            has_gold.add(iid)
        cell, missing = cell_key(it), _missing_fields(it)
        if missing:
            incomplete.append(f"{iid} ({', '.join(missing)})")
        elif cell:
            cell_by_id[iid] = cell

    seen: set[str] = set()
    score_by_id: dict[str, float] = {}
    gold_by_id: dict[str, float] = {}
    for s in scores:
        iid = s.get("item_id") if isinstance(s, dict) else None
        if not isinstance(iid, str) or iid not in output_by_id or iid in seen:
            unmatched.append(str(iid))
            continue
        seen.add(iid)
        score = answer_score(s)
        if score is not None:
            score_by_id[iid] = score
        gold = gold_score(s)
        if gold is not None:
            gold_by_id[iid] = gold

    unscored = [iid for iid in output_by_id if iid not in score_by_id]
    # A batch made by hand may leave its gold answers out. Then the scores say which there are.
    gold_ids = has_gold or set(gold_by_id)
    unscored_gold = [
        iid for iid in output_by_id if gold_ids and not (iid in gold_ids and iid in gold_by_id)
    ]
    complete = bool(output_by_id) and not (incomplete or unscored or unscored_gold or unmatched)

    # Group (output, score) pairs by cell.
    cells: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    for iid, cell in cell_by_id.items():
        if iid not in score_by_id:
            continue
        cells.setdefault(cell, []).append((output_by_id[iid], score_by_id[iid]))

    multi: Counter[str] = Counter()  # cells per model
    zero_var: Counter[str] = Counter()
    suspicious: list[SuspiciousCell] = []
    empty_scored: list[EmptyScoredCell] = []
    for cell, pairs in cells.items():
        # Empty-output check, PER ITEM (not only when the whole cell is empty):
        # any blank/whitespace output that earned a non-zero score means the
        # judge credited nothing as quality — the thinking-mode bug that the
        # variance check can't see. A cell mixing real outputs with an
        # empty-scored-nonzero sample must still be flagged.
        empty_nonzero = [sc for o, sc in pairs if not o.strip() and sc > 0]
        if empty_nonzero:
            empty_scored.append(
                EmptyScoredCell(
                    candidate=cell[0], task_id=cell[1], scenario_id=cell[2],
                    score=max(empty_nonzero),
                )
            )

        # Variance (stamping) check runs over NON-EMPTY outputs only. Empty/
        # errored samples legitimately score 0, and including them would inject
        # artificial score variance that masks stamping on the remaining real
        # samples of the cell.
        real_pairs = [(o, sc) for o, sc in pairs if o.strip()]
        distinct_outputs = {o for o, _ in real_pairs}
        if len(distinct_outputs) < 2:
            continue  # single-output (deterministic) or all-empty cell — excluded
        multi[cell[0]] += 1
        distinct_scores = {sc for _, sc in real_pairs}
        if len(distinct_scores) == 1:
            zero_var[cell[0]] += 1
            suspicious.append(
                SuspiciousCell(
                    candidate=cell[0], task_id=cell[1], scenario_id=cell[2],
                    n_distinct_outputs=len(distinct_outputs),
                    score=next(iter(distinct_scores)),
                )
            )

    def looks_stamped(n_zero_var: int, n_multi: int) -> bool:
        return n_multi >= min_multi_output_cells and n_zero_var / n_multi > zero_variance_fail_frac

    n_multi, n_zero_var = multi.total(), zero_var.total()
    # A model on its own too: next to an honest one, a stamped model is only half the cells.
    stamped_models = sorted(m for m in multi if looks_stamped(zero_var[m], multi[m]))
    stamped = bool(stamped_models) or looks_stamped(n_zero_var, n_multi)

    # One gold answer, several scores, each equal to that of the answer next to it: copied.
    # (Among a handful of scores that can be chance.)
    scores_per_gold: dict[tuple[str, str], set[float]] = {}
    for iid, (_model, task, scn) in cell_by_id.items():
        if iid in gold_by_id:
            scores_per_gold.setdefault((task, scn), set()).add(gold_by_id[iid])
    gold_copied = (
        len(gold_by_id) >= min_multi_output_cells
        and gold_by_id == score_by_id
        and any(len(found) > 1 for found in scores_per_gold.values())
    )
    passed = complete and not (stamped or gold_copied or empty_scored)

    notes: list[str] = []
    if not batch_items:
        notes.append("EMPTY BATCH: judge-batch.json holds no answers, so nothing was judged.")
    if incomplete:
        notes.append(
            f"INCOMPLETE: {len(incomplete)} item(s) in judge-batch.json lack a field: "
            f"{first_few(incomplete)}. Each needs item_id, candidate, task_id, scenario_id and "
            f"candidate_output (the answer)."
        )
    if unscored:
        notes.append(
            f"UNSCORED: {len(unscored)} answer(s) without a score from the judge: "
            f"{first_few(unscored)}. Each needs one entry in judge-scores.json with a number "
            f"from 0 to 100 and no judge_error tag."
        )
    if unscored_gold:
        notes.append(
            f"GOLD UNSCORED: {len(unscored_gold)} item(s) without a gold answer or without a "
            f"score for it: {first_few(unscored_gold)}. If judge-batch.json holds no "
            f"baseline_output for them, complete baselines.json, re-run prepare-batch and "
            f"judge again."
        )
    if unmatched:
        notes.append(
            f"UNMATCHED: {len(unmatched)} item_id(s) that fit no single answer (not in "
            f"judge-batch.json, used twice, or not text): {first_few(unmatched)}. Copy each "
            f"item_id unchanged."
        )
    if stamped:
        counts = first_few([f"{m}: {zero_var[m]} of {multi[m]} cells" for m in stamped_models])
        notes.append(
            "STAMPED: distinct candidate outputs systematically received identical "
            f"scores ({counts or 'over all models'}) — the scoring stage likely recycled prior "
            "scores instead of judging each sample. Re-run judging per-item."
        )
    if gold_copied:
        notes.append(
            "GOLD COPIED: every gold answer got exactly the score of the answer next to it, "
            "which makes every model reach 100% of the judge. Score each gold answer on its own."
        )
    if empty_scored:
        notes.append(
            f"EMPTY-SCORED: {len(empty_scored)} cell(s) had an empty/whitespace "
            f"candidate output scored as real quality (thinking-mode bug — model "
            f"emitted only hidden reasoning). These must score 0, not pass through."
        )
    if not notes:
        if n_multi < min_multi_output_cells:
            notes.append(
                f"Only {n_multi} multi-output cell(s) (< {min_multi_output_cells}); "
                f"too little signal to judge stamping. No empty-scored cells. PASS."
            )
        else:
            notes.append("Score variance tracks output variance + no empty-scored cells — consistent with genuine judging.")

    return ScoreIntegrityReport(
        passed=passed,
        complete=complete,
        multi_output_cells=n_multi,
        zero_variance_cells=n_zero_var,
        zero_variance_fraction=(n_zero_var / n_multi) if n_multi else 0.0,
        threshold=zero_variance_fail_frac,
        min_multi_output_cells=min_multi_output_cells,
        suspicious_cells=sorted(suspicious, key=lambda c: (c.task_id, c.candidate, c.scenario_id)),
        empty_scored_cells=sorted(empty_scored, key=lambda c: (c.task_id, c.candidate, c.scenario_id)),
        unscored_items=unscored,
        unscored_baselines=unscored_gold,
        unmatched_ids=unmatched,
        incomplete_items=incomplete,
        stamped=stamped,
        stamped_models=stamped_models,
        gold_copied=gold_copied,
        note=" ".join(notes),
    )
