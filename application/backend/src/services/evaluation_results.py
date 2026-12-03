"""Success per model and scene, and per model, with a Wilson score interval.

Only scored trials count. With a handful of trials per cell a normal-approximation interval is useless (it
collapses to a point at 0/5 or 5/5); the Wilson interval stays inside [0, 1] and is honest about small n.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING

from schemas.evaluation import EvaluationResults, ModelResult, ModelSceneResult, SuccessStats

if TYPE_CHECKING:
    from collections.abc import Iterable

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


def _stats(trials: Iterable[EvaluationTrial], successful: set[str]) -> SuccessStats:
    trials = list(trials)
    scored = [trial for trial in trials if trial.status == "scored" and trial.outcome is not None]
    successes = sum(trial.outcome in successful for trial in scored)
    interval = wilson_interval(successes, len(scored))
    times = [trial.time_to_release_s for trial in scored if trial.time_to_release_s is not None]
    return SuccessStats(
        n=len(scored),
        successes=successes,
        success_rate=successes / len(scored) if scored else None,
        ci_low=interval[0] if interval else None,
        ci_high=interval[1] if interval else None,
        planned=len(trials),
        outcomes=dict(Counter(trial.outcome for trial in scored if trial.outcome is not None)),
        mean_time_to_release_s=sum(times) / len(times) if times else None,
    )


def evaluation_results(evaluation: Evaluation) -> EvaluationResults:
    """Success per model and scene, and per model over every scene."""
    successful = {outcome.name for outcome in evaluation.outcomes if outcome.success}
    cells = [
        ModelSceneResult(
            model_id=model.model_id,
            scene_id=scene.id,
            **_stats(
                (t for t in evaluation.trials if t.model_id == model.model_id and t.scene_id == scene.id), successful
            ).model_dump(),
        )
        for model in evaluation.models
        for scene in evaluation.scenes
    ]
    models = [
        ModelResult(
            model_id=model.model_id,
            name=model.name,
            **_stats((t for t in evaluation.trials if t.model_id == model.model_id), successful).model_dump(),
        )
        for model in evaluation.models
    ]
    return EvaluationResults(evaluation_id=evaluation.id, cells=cells, models=models)
