"""Success per model and scene, and per model, with a Wilson score interval; and the trials carrying each label.

Only scored trials count: an aborted attempt is not a test of the model, so it is counted apart (``aborted``) and
never in the denominator ("8/10 succeeded · 2 aborted").

With a handful of trials per cell a normal-approximation interval is useless (it
collapses to a point at 0/5 or 5/5); the Wilson interval stays inside [0, 1] and is honest about small n.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING

from schemas.evaluation import (
    INTERRUPTED_BY,
    EvaluationResults,
    ModelResult,
    ModelSceneResult,
    MultiEvalConfig,
    SuccessStats,
    normalize_item_outcomes,
    trial_matches_slot,
    trial_target_count,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from uuid import UUID

    from schemas.evaluation import Evaluation, EvaluationTrial

Z_95 = 1.959963984540054
"""The standard normal quantile for a two-sided 95 % interval."""


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """The Wilson score interval for ``successes`` out of ``n``; ``None`` when ``n`` is 0."""
    if n < 0 or not 0 <= successes <= n:
        raise ValueError(f"{successes} successes out of {n} trials")
    if n == 0:
        return None
    p = successes / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # Clamp float noise: at 0/n the low end is exactly 0, at n/n the high end exactly 1.
    return max(0.0, centre - half), min(1.0, centre + half)


def _aborted(trial: EvaluationTrial) -> int:
    """Attempts of the trial aborted: run again after an abort, or stopped by a closed session and not scored."""
    interrupted = trial.status == "stopped" and trial.ended_by in INTERRUPTED_BY and trial.result is None
    return trial.aborts + interrupted


def _stats(trials: Iterable[EvaluationTrial], multi_eval: MultiEvalConfig | None = None) -> SuccessStats:
    """Over the trials planned to run: a skipped trial is never planned, scored or aborted."""
    trials = [trial for trial in trials if trial.status != "skipped"]
    scored = [trial for trial in trials if trial.status == "scored" and trial.result is not None]
    successes = sum(trial.result == "success" for trial in scored)
    interval = wilson_interval(successes, len(scored))
    items_succeeded = 0
    items_total = 0
    if multi_eval is not None:
        for trial in scored:
            target = trial_target_count(multi_eval, trial.scene_id)
            items = normalize_item_outcomes(trial.item_outcomes, target_count=target, pad_missing_as_fail=True)
            items_succeeded += sum(o == "success" for o in items)
            items_total += len(items)
    item_interval = wilson_interval(items_succeeded, items_total) if items_total > 0 else None
    return SuccessStats(
        n=len(scored),
        successes=successes,
        success_rate=successes / len(scored) if scored else None,
        ci_low=interval[0] if interval else None,
        ci_high=interval[1] if interval else None,
        planned=len(trials),
        aborted=sum(_aborted(trial) for trial in trials),
        labels=dict(Counter(str(label_id) for trial in scored for label_id in set(trial.label_ids))),
        items_succeeded=items_succeeded,
        items_total=items_total,
        item_success_rate=items_succeeded / items_total if items_total > 0 else None,
        item_ci_low=item_interval[0] if item_interval else None,
        item_ci_high=item_interval[1] if item_interval else None,
        avg_items_succeeded=items_succeeded / len(scored) if (multi_eval is not None and scored) else None,
    )


def _skipped(trials: Iterable[EvaluationTrial]) -> int:
    return sum(trial.status == "skipped" for trial in trials)


def _not_run(trials: Iterable[EvaluationTrial]) -> int:
    """Trials neither scored nor skipped: pending, running, or stopped without a result."""
    return sum(trial.status not in {"scored", "skipped"} for trial in trials)


def evaluation_results(evaluation: Evaluation, trained_on_set: Collection[UUID] = ()) -> EvaluationResults:
    """Success per model and scene, and per model over every scene; ``trained_on_set``: the models trained on
    recordings of this evaluation's scene set."""

    def trials_of(slot: int, scene_id: str | None = None) -> list[EvaluationTrial]:
        model = evaluation.models[slot]
        return [
            t
            for t in evaluation.trials
            if trial_matches_slot(t, slot, model) and (scene_id is None or t.scene_id == scene_id)
        ]

    cells = [
        ModelSceneResult(
            model_id=model.model_id,
            slot=slot,
            scene_id=scene.id,
            skipped=_skipped(trials_of(slot, scene.id)),
            **_stats(trials_of(slot, scene.id), evaluation.multi_eval).model_dump(),
        )
        for slot, model in enumerate(evaluation.models)
        for scene in evaluation.scenes
    ]
    models = [
        ModelResult(
            model_id=model.model_id,
            slot=slot,
            name=model.name,
            trained_on_set=model.model_id in trained_on_set,
            skipped=_skipped(trials_of(slot)),
            not_run=_not_run(trials_of(slot)),
            **_stats(trials_of(slot), evaluation.multi_eval).model_dump(),
        )
        for slot, model in enumerate(evaluation.models)
    ]
    return EvaluationResults(evaluation_id=evaluation.id, cells=cells, models=models)
