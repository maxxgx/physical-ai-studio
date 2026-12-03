from uuid import uuid4

import pytest

from schemas.evaluation import DEFAULT_OUTCOMES, Evaluation, EvaluationModel, Scene
from services.evaluation_results import evaluation_results, wilson_interval
from services.evaluation_schedule import build_schedule


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [
        # Reference values (Wilson 1927; as statsmodels' proportion_confint(method="wilson") gives them).
        (0, 5, 0.0, 0.4345),
        (5, 5, 0.5655, 1.0),
        (3, 5, 0.2307, 0.8824),
        (8, 10, 0.4902, 0.9433),
        (1, 1, 0.2065, 1.0),
        (50, 100, 0.4038, 0.5962),
    ],
)
def test_wilson_interval_matches_reference_values(successes: int, n: int, low: float, high: float) -> None:
    interval = wilson_interval(successes, n)
    assert interval is not None
    assert interval[0] == pytest.approx(low, abs=1e-4)
    assert interval[1] == pytest.approx(high, abs=1e-4)


def test_wilson_interval_without_trials_is_none_and_rejects_impossible_counts() -> None:
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def _evaluation() -> Evaluation:
    scenes = [Scene(id="S1", name="Left", prompt="pick"), Scene(id="S2", name="Right", prompt="pick")]
    models = [EvaluationModel(model_id=uuid4(), backend="torch", name=name) for name in ("F", "H")]
    return Evaluation(
        id=uuid4(),
        project_id=uuid4(),
        name="Friday",
        scene_set_id=None,
        scenes=scenes,
        models=models,
        trials_per_scene=3,
        order="blocked",
        time_limit_s=60,
        outcomes=DEFAULT_OUTCOMES,
        control={},
        after_trial="teleop",
        environment_id=None,
        dataset_id=None,
        operator="",
        notes="",
        status="running",
        trials=build_schedule(scenes, [m.model_id for m in models], 3, "blocked"),
    )


def test_results_count_only_scored_trials_per_model_and_scene() -> None:
    evaluation = _evaluation()
    f, h = (model.model_id for model in evaluation.models)

    def score(model, scene, outcomes, times=None):
        trials = [t for t in evaluation.trials if t.model_id == model and t.scene_id == scene]
        for trial, outcome, time in zip(trials, outcomes, times or [None] * len(outcomes), strict=False):
            trial.status, trial.outcome, trial.time_to_release_s = "scored", outcome, time

    score(f, "S1", ["success", "success", "dropped"], [10.0, 20.0, None])
    score(f, "S2", ["success", "success", "success"])
    score(h, "S1", ["wrong box"])  # two left unscored

    results = evaluation_results(evaluation)
    cells = {(cell.model_id, cell.scene_id): cell for cell in results.cells}
    assert [(cell.model_id, cell.scene_id) for cell in results.cells] == [(f, "S1"), (f, "S2"), (h, "S1"), (h, "S2")]

    f1 = cells[f, "S1"]
    assert (f1.n, f1.successes, f1.planned) == (3, 2, 3)
    assert f1.success_rate == pytest.approx(2 / 3)
    assert (f1.ci_low, f1.ci_high) == pytest.approx(wilson_interval(2, 3))
    assert f1.outcomes == {"success": 2, "dropped": 1}
    assert f1.mean_time_to_release_s == pytest.approx(15.0)

    h1 = cells[h, "S1"]
    assert (h1.n, h1.successes, h1.success_rate, h1.planned) == (1, 0, 0.0, 3)
    h2 = cells[h, "S2"]
    assert (h2.n, h2.success_rate, h2.ci_low, h2.ci_high) == (0, None, None, None)

    by_model = {model.model_id: model for model in results.models}
    assert (by_model[f].name, by_model[f].n, by_model[f].successes, by_model[f].planned) == ("F", 6, 5, 6)
    assert (by_model[f].ci_low, by_model[f].ci_high) == pytest.approx(wilson_interval(5, 6))
    assert (by_model[h].n, by_model[h].successes) == (1, 0)


def test_any_outcome_marked_success_counts() -> None:
    evaluation = _evaluation()
    successful = {"success", "wrong box"}
    evaluation.outcomes = [o.model_copy(update={"success": o.name in successful}) for o in evaluation.outcomes]
    trial = evaluation.trials[0]
    trial.status, trial.outcome = "scored", "wrong box"
    assert evaluation_results(evaluation).cells[0].successes == 1
