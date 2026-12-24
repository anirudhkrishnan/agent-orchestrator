"""The HARD RULE — every self-improving loop must pass the integrity gates
before it is allowed to change anything.

Why
---
Self-improvement amplifies risk. An autonomous loop that re-bakes, adds
scenarios, or rewrites routing on its own will, if unguarded, manufacture
confident-but-wrong results at scale — for example by acting on scores that
were copied instead of judged. So the design constraint for ALL three loops
(A: learn-from-mistakes, B: learn-from-new-models, C: learn-from-research) is
identical and non-negotiable:

    No loop may COMMIT a change derived from eval data that has not passed
    the score-integrity gate (and, where a routing/scope is touched, the
    completeness gate).

This module checks the first part; the completeness gate runs in
`orchestrator.audit`. The shipped loops only write staging and proposal files,
so they have nothing to commit. If you add a commit step, wrap it in
`require_integrity(...)` or the `@gated` decorator, or run `gate-check` first.
Acting on data that fails the gate then raises IntegrityGateError and aborts —
loudly, never silently.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

from orchestrator.evaluation.batch import load_judged_run
from orchestrator.evaluation.integrity import ScoreIntegrityReport, check_score_integrity


class IntegrityGateError(RuntimeError):
    """Raised when a self-improving loop tries to act on data that fails the
    integrity gate. Loops must NOT catch-and-ignore this."""


def require_integrity(
    run_dir: Path,
    *,
    zero_variance_fail_frac: float = 0.7,
    allow_override: bool = False,
) -> ScoreIntegrityReport:
    """Assert the eval data in `run_dir` passed the score-integrity gate.

    Loads judge-batch.json + judge-scores.json and runs the same skipped-answer
    / copied-score / empty-output check `finalize` uses. Fails closed on degenerate
    state (corrupt/empty files). Returns the report of a run that may be used, and
    raises IntegrityGateError otherwise.

    Args:
        run_dir: A completed bake-off run directory.
        zero_variance_fail_frac: forwarded to the gate.
        allow_override: if True, a FAILED variance gate prints a loud warning
            and does not raise. This is the ONLY escape hatch and exists for a
            human-confirmed legitimately-uniform run; loops never set it
            themselves. Degenerate state (missing/corrupt/empty files) and
            answers without a score are NEVER overridable — there is no
            legitimate "uniform" reading of no data.

    Raises:
        IntegrityGateError: if the gate fails (and not overridden), or if the
            required files are missing/corrupt/empty (fail-closed: degenerate
            data is NOT a pass).
    """
    batch_path = run_dir / "judge-batch.json"
    scores_path = run_dir / "judge-scores.json"
    missing = [p.name for p in (batch_path, scores_path) if not p.exists()]
    if missing:
        raise IntegrityGateError(
            f"Integrity gate cannot run: {' and '.join(missing)} missing in {run_dir}. "
            f"It needs the answers (judge-batch.json) next to their scores "
            f"(judge-scores.json) (fail-closed)."
        )

    try:
        batch_items, scores = load_judged_run(run_dir)
    except ValueError as e:
        raise IntegrityGateError(f"INTEGRITY GATE FAILED for {run_dir}: {e}") from e
    report = check_score_integrity(
        batch_items, scores, zero_variance_fail_frac=zero_variance_fail_frac
    )
    if not report.passed:
        if not (allow_override and report.complete):
            raise IntegrityGateError(
                f"INTEGRITY GATE FAILED for {run_dir}: {report.note} "
                f"No change may be derived from this data. Re-judge per-item, then retry."
            )
        # The escape hatch must be LOUD: an override is a human taking explicit
        # responsibility for a failed gate, never a silent pass-through.
        print(
            f"WARNING [guard]: INTEGRITY GATE FAILED for {run_dir} but was "
            f"OVERRIDDEN (allow_override=True): {report.note} Proceeding on "
            f"human-confirmed override — if no human actually confirmed this run as "
            f"legitimately uniform, stop and re-judge.",
            file=sys.stderr,
        )
    return report


def gated(get_run_dir):
    """Decorator: gate a loop's commit function on the integrity of a run dir.

    `get_run_dir` is a callable that, given the same args as the wrapped
    function, returns the run_dir to gate (or None to skip — e.g. Loop B/C
    steps that don't consume eval scores directly).

    Usage:
        @gated(lambda proposal: proposal.run_dir)
        def commit_rebake(proposal): ...
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            run_dir = get_run_dir(*args, **kwargs)
            if run_dir is not None:
                require_integrity(Path(run_dir))
            return fn(*args, **kwargs)
        return wrapper
    return decorator
