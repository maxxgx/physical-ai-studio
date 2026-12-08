from uuid import uuid4

import pytest

from schemas.evaluation import Evaluation, EvaluationLabel, EvaluationModel, Scene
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


SLIP, REGRASP = uuid4(), uuid4()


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
        labels=[
            EvaluationLabel(id=SLIP, name="Slip", color="blue"),
            EvaluationLabel(id=REGRASP, name="Regrasp", color="orange"),
        ],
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

    def score(model, scene, results, labels=None):
        trials = [t for t in evaluation.trials if t.model_id == model and t.scene_id == scene]
        for trial, result, carried in zip(trials, results, labels or [[]] * len(results), strict=False):
            trial.status, trial.result, trial.label_ids = "scored", result, carried

    score(f, "S1", ["success", "success", "fail"], [[SLIP], [], [SLIP, REGRASP]])
    score(f, "S2", ["success", "success", "success"])
    score(h, "S1", ["fail"])  # two left unscored

    results = evaluation_results(evaluation)
    cells = {(cell.model_id, cell.scene_id): cell for cell in results.cells}
    assert [(cell.model_id, cell.scene_id) for cell in results.cells] == [(f, "S1"), (f, "S2"), (h, "S1"), (h, "S2")]

    f1 = cells[f, "S1"]
    assert (f1.n, f1.successes, f1.planned, f1.aborted) == (3, 2, 3, 0)
    assert f1.success_rate == pytest.approx(2 / 3)
    assert (f1.ci_low, f1.ci_high) == pytest.approx(wilson_interval(2, 3))
    # Trials carrying each label, a success or not: Slip 2/3, Regrasp 1/3.
    assert f1.labels == {str(SLIP): 2, str(REGRASP): 1}

    h1 = cells[h, "S1"]
    assert (h1.n, h1.successes, h1.success_rate, h1.planned) == (1, 0, 0.0, 3)
    h2 = cells[h, "S2"]
    assert (h2.n, h2.success_rate, h2.ci_low, h2.ci_high) == (0, None, None, None)

    by_model = {model.model_id: model for model in results.models}
    assert (by_model[f].name, by_model[f].n, by_model[f].successes, by_model[f].planned) == ("F", 6, 5, 6)
    assert (by_model[f].ci_low, by_model[f].ci_high) == pytest.approx(wilson_interval(5, 6))
    assert by_model[f].labels == {str(SLIP): 2, str(REGRASP): 1}
    assert (by_model[h].n, by_model[h].successes) == (1, 0)


def test_aborted_attempts_are_counted_apart_and_never_in_the_rate() -> None:
    evaluation = _evaluation()
    first, second, third = evaluation.trials[:3]
    first.status, first.result, first.aborts = "scored", "success", 2  # aborted twice, then run and scored
    second.status, second.ended_by = "stopped", "session_closed"  # interrupted, not retried yet
    third.status, third.ended_by = "stopped", "operator"  # stopped, waiting for its result: not aborted
    third.label_ids = [SLIP]  # labels of a trial not scored yet do not count
    cell = evaluation_results(evaluation).cells[0]
    assert (cell.n, cell.successes, cell.aborted, cell.success_rate) == (1, 1, 3, 1.0)
    assert cell.labels == {}
