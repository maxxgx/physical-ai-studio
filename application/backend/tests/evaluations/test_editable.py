"""Only the latest result can change, and only until the next Start."""

from __future__ import annotations

import pytest

from exceptions import EvaluationError
from schemas.evaluation import TrialAnnotation, TrialScore
from services.evaluation_service import EvaluationService
from tests.runtime_session.fixtures import make_environment

from .test_runner import _evaluation, _go, _read, _until


async def _score(runner, seeded, evaluation, index: int, result: str, **fields):
    return await runner.score_trial(
        seeded.project_id, evaluation.id, index, TrialScore(result=result, attempt=1, **fields)
    )


async def test_the_latest_result_is_editable_until_the_next_start(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    first = await _score(runner, seeded, evaluation, 0, "success")
    assert first.editable
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    assert (await _read(db_factory, seeded, evaluation)).trials[0].editable
    # Edit [E] on the latest: allowed, any number of times.
    edited = await _score(runner, seeded, evaluation, 0, "fail", notes="dropped it")
    assert (edited.result, edited.notes, edited.editable) == ("fail", "dropped it", True)

    await _go(runner, seeded.project_id, evaluation.id, 1, session.id)
    read = await _read(db_factory, seeded, evaluation)
    assert not any(trial.editable for trial in read.trials)  # a trial runs: nothing older changes
    with pytest.raises(EvaluationError) as refused:
        await _score(runner, seeded, evaluation, 0, "success")
    assert refused.value.error_code == "trial_locked"
    with pytest.raises(EvaluationError) as refused:
        async with db_factory() as db:
            await EvaluationService(db).annotate_trial(
                seeded.project_id, evaluation.id, 0, TrialAnnotation(attempt=1, notes="late")
            )
    assert refused.value.error_code == "trial_locked"

    await _score(runner, seeded, evaluation, 1, "success")
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    read = await _read(db_factory, seeded, evaluation)
    # Between trials, all previously scored trials can be edited (labels, vibe, score, note) or re-run.
    assert [trial.editable for trial in read.trials] == [True, True, *([False] * (len(read.trials) - 2))]
    updated_first = await _score(runner, seeded, evaluation, 0, "fail")
    assert updated_first.result == "fail"
    # Re-running an earlier scored trial resets it back to pending.
    rerun = await runner.reset_trial(seeded.project_id, evaluation.id, 0, updated_first.attempt)
    assert rerun.status == "pending"
    assert rerun.result is None
    async with db_factory() as db:
        noted = await EvaluationService(db).annotate_trial(
            seeded.project_id, evaluation.id, 1, TrialAnnotation(attempt=1, notes="clean")
        )
    assert noted.notes == "clean"


async def test_success_is_refused_on_a_trial_that_keeps_timeout(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=0.5)
    timeout = evaluation.labels[-1].id
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await _until(lambda: runner.running_trial(evaluation.id) is None, within=15)
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.result, trial.label_ids, trial.editable) == ("fail", [timeout], True)
    with pytest.raises(EvaluationError) as refused:
        await _score(runner, seeded, evaluation, 0, "success")
    assert (refused.value.error_code, refused.value.http_status) == ("timeout_success", 400)
    # Taking Timeout off makes it a Success.
    fixed = await _score(runner, seeded, evaluation, 0, "success", remove_label_ids=[timeout])
    assert (fixed.result, fixed.label_ids) == ("success", [])
