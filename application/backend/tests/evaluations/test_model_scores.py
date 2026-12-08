"""Per-model scores in pick order on every summary, and skipped / not run in results."""

from __future__ import annotations

from uuid import uuid4

from schemas.evaluation import Evaluation, EvaluationModel, EvaluationTrial, Scene
from services.evaluation_results import evaluation_results


def _evaluation(statuses: dict[int, tuple[str, str | None]]) -> Evaluation:
    a, b = uuid4(), uuid4()
    trials = []
    for index in range(6):
        model = b if index % 2 else a  # b is picked first: slot 0
        status, result = statuses.get(index, ("pending", None))
        trials.append(
            EvaluationTrial(
                index=index, model_id=model, scene_id="S1", repeat=index // 2, prompt="p", status=status, result=result
            )
        )
    return Evaluation(
        project_id=uuid4(),
        name="Friday",
        scene_set_id=None,
        scenes=[Scene(id="S1", name="Near", prompt="p")],
        models=[EvaluationModel(model_id=b, backend="torch"), EvaluationModel(model_id=a, backend="torch")],
        trials_per_scene=3,
        order="same",
        time_limit_s=None,
        labels=[],
        control={},
        after_trial="hold",
        environment_id=None,
        dataset_id=None,
        operator="",
        notes="",
        status="running",
        finished_early=False,
        trials=trials,
    )


def test_model_scores_follow_the_pick_order_and_count_skipped_apart() -> None:
    evaluation = _evaluation(
        {
            0: ("scored", "success"),
            2: ("scored", "fail"),
            4: ("skipped", None),
            1: ("scored", "success"),
            3: ("stopped", None),
        }
    )
    b, a = (model.model_id for model in evaluation.models)
    assert [(s.model_id, s.slot, s.successes, s.n, s.planned, s.skipped) for s in evaluation.model_scores] == [
        (b, 0, 1, 1, 3, 0),
        (a, 1, 1, 2, 2, 1),
    ]
    summary = evaluation.model_dump(exclude={"trials", "current_trial", "next_trial", "live"})
    assert [score["slot"] for score in summary["model_scores"]] == [0, 1]


def test_results_count_skipped_and_not_run_and_mark_trained_on_set() -> None:
    evaluation = _evaluation({0: ("scored", "success"), 2: ("skipped", None), 4: ("skipped", None)})
    b, a = (model.model_id for model in evaluation.models)
    results = evaluation_results(evaluation, trained_on_set={a})
    by_model = {model.model_id: model for model in results.models}
    assert (by_model[a].skipped, by_model[a].not_run, by_model[a].planned, by_model[a].n) == (2, 0, 1, 1)
    assert (by_model[b].skipped, by_model[b].not_run, by_model[b].planned) == (0, 3, 3)
    assert (by_model[a].trained_on_set, by_model[b].trained_on_set) == (True, False)
    cell = next(cell for cell in results.cells if cell.model_id == a)
    assert (cell.skipped, cell.planned) == (2, 1)
