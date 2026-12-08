"""Prepare, an acknowledged Start, stops that hold before they save, and the live trial the run page follows."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from exceptions import EvaluationError, RuntimeSessionCommandError
from schemas.evaluation import EvaluationUpdate, TrialScore
from services.evaluation_service import EvaluationService
from tests.runtime_session.fixtures import make_environment

from .test_runner import _dataset, _evaluation, _go, _log, _read, _until

if TYPE_CHECKING:
    from runtime_session.session import RuntimeSession
    from services.evaluation_runner import EvaluationRunner


async def _start(runner, seeded, evaluation, index, session, attempt, *, request_id=None, token=None):
    """Prepare (for a fresh token, unless given one), then Start, as the run page does."""
    if token is None:
        token = (await runner.prepare_trial(seeded.project_id, evaluation.id, index, session.id)).prepare_token
    return await runner.start_trial(
        seeded.project_id,
        evaluation.id,
        index,
        session.id,
        attempt,
        request_id=request_id or uuid4().hex[:12],
        prepare_token=token,
    )


def _order(session: RuntimeSession, runner: EvaluationRunner, evaluation_id) -> list[str]:
    """Record what the session does to end a trial, and what the run page would see meanwhile."""
    events: list[str] = []
    hold, end = session.hold, session._end_held_episode

    async def holding(*args, **kwargs):
        events.append(f"hold@{runner.live(evaluation_id).phase}")
        return await hold(*args, **kwargs)

    async def ending(dataset_id, episode_id, *, save):
        events.append("save" if save else "discard")
        return await end(dataset_id, episode_id, save=save)

    session.hold = holding
    session._end_held_episode = ending
    return events


async def test_prepare_loads_the_recording_and_the_exact_model_once(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    loads: list[str] = []
    load_model = session.load_model

    async def counting(*args, **kwargs):
        loads.append(args[0].name)
        return await load_model(*args, **kwargs)

    session.load_model = counting
    prepared = await runner.prepare_trial(seeded.project_id, evaluation.id, 0, session.id)
    assert (prepared.model.model_id, prepared.model.backend, prepared.model.device) == (
        seeded.model_ids[0],
        "torch",
        "cpu",
    )
    assert prepared.trial.status == "pending"
    assert session.state().dataset.dataset_id == seeded.dataset_id
    again = await runner.prepare_trial(seeded.project_id, evaluation.id, 0, session.id)
    assert again.model == prepared.model
    assert loads == ["F"]  # idempotent: nothing loads twice
    assert runner.live(evaluation.id) is None


async def test_start_without_prepare_is_refused(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    with pytest.raises(EvaluationError) as refused:
        await _start(runner, seeded, evaluation, 0, session, 0, token="never-prepared")
    assert refused.value.error_code == "model_not_ready"
    # A token is for its own trial: another trial (another model) is not ready with it.
    token = (await runner.prepare_trial(seeded.project_id, evaluation.id, 0, session.id)).prepare_token
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    other = next(t for t in evaluation.trials if t.model_id != trial.model_id)
    with pytest.raises(EvaluationError) as refused:
        await _start(runner, seeded, evaluation, other.index, session, 0, token=token)
    assert refused.value.error_code == "model_not_ready"
    with pytest.raises(EvaluationError) as refused:
        await _start(runner, seeded, evaluation, 0, session, 3, token=token)
    assert refused.value.error_code == "stale_attempt"


async def test_the_clock_starts_on_the_acknowledgement(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    replies, phases = [], []
    start, open_episode = session.start_model_episode, session._open_model_episode

    async def recording(command):
        replies.append(await start(command))
        return replies[-1]

    async def opening(command):
        phases.append(runner.live(evaluation.id).phase)
        return await open_episode(command)

    session.start_model_episode = recording
    session._open_model_episode = opening
    await runner.prepare_trial(seeded.project_id, evaluation.id, 0, session.id)
    started = await _start(runner, seeded, evaluation, 0, session, 0)
    assert phases == ["starting"]
    assert started.started_at == replies[0].control_acked_at
    assert (started.status, started.attempt) == ("running", 1)
    assert started.runtime is not None
    assert (started.runtime.backend, started.runtime.device_requested, started.runtime.device_resolved) == (
        "torch",
        "cpu",
        None,
    )
    live = runner.live(evaluation.id)
    assert (live.phase, live.control_acked_at, live.attempt) == ("running", started.started_at, 1)


@pytest.mark.parametrize(("code", "half"), [("episode_start_failed", "episode"), ("control_start_failed", "control")])
async def test_a_failed_start_leaves_the_trial_pending_on_the_same_attempt(
    session, runner, db_factory, seeded, code, half
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await runner.prepare_trial(seeded.project_id, evaluation.id, 0, session.id)

    async def failing(_command):
        raise RuntimeSessionCommandError("it broke", error_code=code)

    session.start_model_episode = failing
    with pytest.raises(EvaluationError) as refused:
        await _start(runner, seeded, evaluation, 0, session, 0)
    assert (refused.value.error_code, refused.value.details["half"], refused.value.http_status) == (
        "start_failed",
        half,
        409,
    )
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.status, trial.attempt, trial.started_at, trial.result) == ("pending", 0, None, None)
    assert runner.live(evaluation.id) is None
    assert session.state().control is None


@pytest.mark.parametrize("stop", ["success", "fail", "abort", "time_limit"])
async def test_every_stop_holds_before_it_saves_or_discards(session, runner, db_factory, seeded, stop) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=0.6 if stop == "time_limit" else None)
    events = _order(session, runner, evaluation.id)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await _until(lambda: session.state().dataset.is_recording)
    await asyncio.sleep(0.2)
    if stop == "abort":
        await runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1)
    elif stop in {"success", "fail"}:
        await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result=stop, attempt=1))
    await _until(lambda: runner.running_trial(evaluation.id) is None, within=15)
    assert events == ["hold@stopping", "discard" if stop == "abort" else "save"]
    assert session.state().control is None  # held; the leader never took over
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    if stop == "abort":
        assert (trial.status, trial.aborts) == ("pending", 1)
    else:
        assert (trial.status, trial.result, trial.episode_index) == ("scored", "fail" if stop != "success" else stop, 0)
        assert trial.held_at is not None and trial.held_at >= trial.started_at


async def test_result_and_abort_answer_on_the_hold_before_the_save_is_done(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    (Path(_dataset(seeded).path) / "slow_save").write_text("1.5")
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await _until(lambda: session.state().dataset.is_recording)
    await asyncio.sleep(0.2)

    scored = await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    assert (scored.status, scored.result, scored.episode_index) == ("scored", "success", None)
    live = runner.live(evaluation.id)
    assert (live.phase, live.held_at, live.stop_reason) == ("saving", scored.held_at, "success")
    assert "save" not in [event["event"] for event in _log(seeded)]
    refreshed = await runner.refresh(seeded.project_id, await _read(db_factory, seeded, evaluation))
    assert refreshed.live.phase == "saving"
    # The next trial waits for the save.
    with pytest.raises(EvaluationError) as refused:
        await _start(runner, seeded, evaluation, 1, session, 0)
    assert refused.value.error_code == "session_busy"
    await _until(lambda: runner.running_trial(evaluation.id) is None, within=10)
    assert (await _read(db_factory, seeded, evaluation)).trials[0].episode_index == 0
    assert (await runner.refresh(seeded.project_id, await _read(db_factory, seeded, evaluation))).live is None


async def test_a_stuck_hold_reads_stopping_without_held_at(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    release = asyncio.Event()
    hold = session.hold

    async def stuck(*args, **kwargs):
        await release.wait()
        return await hold(*args, **kwargs)

    session.hold = stuck
    abort = asyncio.create_task(runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1))
    await _until(lambda: runner.live(evaluation.id).phase == "stopping")
    read = await runner.refresh(seeded.project_id, await _read(db_factory, seeded, evaluation))
    assert (read.live.phase, read.live.held_at, read.live.stop_reason) == ("stopping", None, "abort")
    assert not abort.done()  # Abort answers only once the arm holds
    release.set()
    aborted = await abort
    assert aborted.status == "pending"


async def test_skipping_a_model_skips_its_pending_trials_only(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, trials_per_scene=2)
    f, h = seeded.model_ids
    first = evaluation.trials[0]
    await _go(runner, seeded.project_id, evaluation.id, first.index, session.id)
    with pytest.raises(EvaluationError) as refused:
        await runner.skip_model(seeded.project_id, evaluation.id, first.model_id)
    assert refused.value.error_code == "trial_running"
    await runner.score_trial(seeded.project_id, evaluation.id, first.index, TrialScore(result="success", attempt=1))
    await _until(lambda: runner.running_trial(evaluation.id) is None)

    skipped = await runner.skip_model(seeded.project_id, evaluation.id, first.model_id)
    statuses = {(t.model_id, t.status) for t in skipped.trials}
    assert (first.model_id, "skipped") in statuses and (first.model_id, "scored") in statuses
    assert all(t.status == "pending" for t in skipped.trials if t.model_id != first.model_id)
    other = h if first.model_id == f else f
    assert skipped.trials[skipped.next_trial].model_id == other
    assert skipped.status != "finished"
    for trial in [t for t in skipped.trials if t.model_id == other]:
        await _go(runner, seeded.project_id, evaluation.id, trial.index, session.id)
        await runner.score_trial(seeded.project_id, evaluation.id, trial.index, TrialScore(result="fail", attempt=1))
        await _until(lambda: runner.running_trial(evaluation.id) is None)
    done = await _read(db_factory, seeded, evaluation)
    assert (done.status, done.next_trial, done.finished_early) == ("finished", None, False)


async def test_finishing_with_trials_left_is_finished_early(db_factory, seeded) -> None:
    evaluation = await _evaluation(db_factory, seeded)
    async with db_factory() as db:
        finished = await EvaluationService(db).update_evaluation(
            seeded.project_id, evaluation.id, EvaluationUpdate(status="finished")
        )
    assert (finished.status, finished.finished_early) == ("finished", True)


async def test_a_cancelled_time_limit_never_lets_go_of_another_stop(session, runner, db_factory, seeded) -> None:
    """Review r2 #6: the time limit, waiting for the lock, is cancelled by a manual stop whose hold is outstanding;
    it must not clear the trial."""
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=0.4)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    read, hold = runner._read, session.hold
    receipt = asyncio.Event()

    async def slow_read(*args, **kwargs):
        await asyncio.sleep(0.6)  # the time limit fires meanwhile and waits for the lock
        return await read(*args, **kwargs)

    async def slow_hold(*args, **kwargs):
        await receipt.wait()
        return await hold(*args, **kwargs)

    runner._read = slow_read
    session.hold = slow_hold
    stopping = asyncio.create_task(
        runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    )
    await asyncio.sleep(1.2)
    live = runner.live(evaluation.id)
    assert live is not None and (live.phase, live.held_at) == ("stopping", None)  # still owned by the manual stop
    runner._read = read
    receipt.set()
    scored = await asyncio.wait_for(stopping, 15)
    assert (scored.result, scored.held_at is not None) == ("success", True)
