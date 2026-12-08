"""Review #5, #6, #10: one deadline for Start, stop during Start wins, Start rechecks the robot under the lock, and
never hands over without a fresh follower reading."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from exceptions import EvaluationError, RuntimeSessionCommandError
from schemas.runtime_session import ExpectedModel, ModelControlConfig, StartModelEpisodeCommand
from services import evaluation_runner
from tests.runtime_session.fixtures import FOLLOWER_ID, make_environment

from .test_runner import _evaluation, _log, _read, _until


async def _start(runner, seeded, evaluation, index, session, attempt, *, request_id=None):
    """Prepare (for a fresh token), then Start, as the run page does."""
    prepared = await runner.prepare_trial(seeded.project_id, evaluation.id, index, session.id)
    return await runner.start_trial(
        seeded.project_id,
        evaluation.id,
        index,
        session.id,
        attempt,
        request_id=request_id or uuid4().hex[:12],
        prepare_token=prepared.prepare_token,
    )


async def _prepared(session, runner, db_factory, seeded):
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await runner.prepare_trial(seeded.project_id, evaluation.id, 0, session.id)
    await _until(lambda: session.follower_reading()[0] is not None)
    return evaluation


async def test_a_start_that_waited_past_its_deadline_never_hands_over(
    session, runner, db_factory, seeded, monkeypatch
) -> None:
    evaluation = await _prepared(session, runner, db_factory, seeded)
    monkeypatch.setattr(evaluation_runner, "START_BUDGET_S", 0.5)
    taken = asyncio.Event()

    async def hog() -> None:  # the session is busy (a dataset copy, say) longer than the Start may wait
        async with session._lock:
            taken.set()
            await asyncio.sleep(1.5)

    busy = asyncio.create_task(hog())
    await taken.wait()
    with pytest.raises(EvaluationError) as refused:
        await _start(runner, seeded, evaluation, 0, session, 0)
    assert refused.value.error_code == "start_expired"
    await busy
    await asyncio.sleep(0.3)
    assert session.state().control is None  # nothing took over once the session was free
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.status, trial.attempt) == ("pending", 0)
    assert "first_frame" not in [event["event"] for event in _log(seeded)]


async def test_stop_during_start_wins(session, runner, db_factory, seeded) -> None:
    evaluation = await _prepared(session, runner, db_factory, seeded)
    opening, go = asyncio.Event(), asyncio.Event()
    open_episode = session._open_model_episode

    async def slow(command):
        token = await open_episode(command)
        opening.set()
        await go.wait()  # the episode is open; the model has not taken over yet
        return token

    session._open_model_episode = slow
    starting = asyncio.create_task(_start(runner, seeded, evaluation, 0, session, 0))
    await opening.wait()
    # Esc during Starting…: the client knows only attempt 0.
    stopping = asyncio.create_task(runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=0))
    await asyncio.sleep(0.2)
    go.set()
    with pytest.raises(EvaluationError) as refused:
        await starting
    assert refused.value.error_code == "start_cancelled"
    trial = await asyncio.wait_for(stopping, 10)
    assert (trial.status, trial.attempt) == ("pending", 0)
    assert session.state().control is None  # the model never drove
    await _until(lambda: "discard" in [event["event"] for event in _log(seeded)])


async def test_start_rechecks_the_robot_and_environment_under_the_lock(session, runner, db_factory, seeded) -> None:
    await _prepared(session, runner, db_factory, seeded)
    model = session.state().model

    def command(**changes) -> StartModelEpisodeCommand:
        return StartModelEpisodeCommand(
            dataset_id=seeded.dataset_id,
            episode_id=f"eval-{uuid4().hex[:6]}",
            task="Put the battery in the blue box",
            control=ModelControlConfig(task="Put the battery in the blue box", hz=50, grace_s=0),
            expect=ExpectedModel(model_id=model.model_id, backend=model.backend, device=model.device),
            **{"follower_id": FOLLOWER_ID, "environment_generation": session.environment_generation, **changes},
        )

    for changes in ({"follower_id": uuid4()}, {"environment_generation": session.environment_generation + 1}):
        with pytest.raises(RuntimeSessionCommandError) as refused:
            await session.start_model_episode(command(**changes))
        assert refused.value.error_code == "environment_mismatch"
    assert session.state().control is None
    assert not session.state().dataset.is_recording
    started = await session.start_model_episode(command())
    assert started.model.model_id == model.model_id


async def test_no_handover_without_a_fresh_follower_reading(session, runner, db_factory, seeded, tmp_path) -> None:
    evaluation = await _prepared(session, runner, db_factory, seeded)
    Path(f"{tmp_path / str(FOLLOWER_ID)}.jsonl.freeze").touch()  # its feedback stalls
    await asyncio.sleep(0.8)
    with pytest.raises(EvaluationError) as refused:
        await _start(runner, seeded, evaluation, 0, session, 0)
    assert refused.value.error_code == "follower_stale"
    assert session.state().control is None
    assert (await _read(db_factory, seeded, evaluation)).trials[0].status == "pending"


async def _http_start(runner, seeded, evaluation, session, request_id: str):
    """Prepare and Start through the route functions and their request schemas, as the run page sends them."""
    from api import evaluations as routes
    from schemas.evaluation import TrialPrepare, TrialStart

    prepared = await routes.prepare_trial(
        seeded.project_id, evaluation.id, 0, TrialPrepare(session_id=session.id), runner
    )
    body = TrialStart.model_validate(
        {"session_id": session.id, "attempt": 0, "request_id": request_id, "prepare_token": prepared.prepare_token}
    )
    return await routes.start_trial(seeded.project_id, evaluation.id, 0, body, runner)


async def _http_abort(runner, seeded, evaluation, body: dict):
    from api import evaluations as routes
    from schemas.evaluation import TrialAttempt

    return await routes.abort_trial(seeded.project_id, evaluation.id, 0, TrialAttempt.model_validate(body), runner)


async def test_first_attempt_esc_names_the_start_and_wins_even_before_it_registers(
    session, runner, db_factory, seeded
) -> None:
    """Review r2 #1: the first Start's Esc arrives while the Start still reads the trial (before it registers)."""
    evaluation = await _prepared(session, runner, db_factory, seeded)
    from pydantic import ValidationError

    from schemas.evaluation import TrialAttempt

    with pytest.raises(ValidationError):
        TrialAttempt.model_validate({"attempt": 0})  # what the old UI sent: never valid
    read, go = runner._read, asyncio.Event()
    paused = asyncio.Event()

    async def slow_read(*args, **kwargs):
        if not paused.is_set():
            paused.set()
            await go.wait()  # the Start reads the trial; the abort lands now
        return await read(*args, **kwargs)

    runner._read = slow_read
    starting = asyncio.create_task(_http_start(runner, seeded, evaluation, session, "start-first-1"))
    await paused.wait()
    stopping = asyncio.create_task(
        _http_abort(runner, seeded, evaluation, {"request_id": "start-first-1", "session_id": session.id})
    )
    await asyncio.sleep(0.1)
    go.set()
    with pytest.raises(EvaluationError) as refused:
        await starting
    assert refused.value.error_code == "start_cancelled"
    held = await asyncio.wait_for(stopping, 15)
    assert (held.status, held.attempt) == ("pending", 0)
    assert held.held_at is not None  # a receipt from the worker, not a phase name
    assert session.state().control is None
    runner._read = read
    # A cancelled id never poisons a retry: a fresh id and episode run.
    started = await _http_start(runner, seeded, evaluation, session, "start-retry-2")
    assert (started.status, started.attempt) == ("running", 1)
    with pytest.raises(EvaluationError) as reused:
        await _http_start(runner, seeded, evaluation, session, "start-first-1")
    assert reused.value.error_code in {"start_cancelled", "trial_running", "trial_not_pending"}


async def test_a_stop_before_the_start_was_sent_holds_teleop_and_the_start_never_runs(
    session, runner, db_factory, seeded
) -> None:
    from schemas.runtime_session import TeleopControlConfig

    evaluation = await _prepared(session, runner, db_factory, seeded)
    await session.set_control(TeleopControlConfig())  # the operator drives with the leader between trials
    held = await _http_abort(runner, seeded, evaluation, {"request_id": "start-early-1", "session_id": session.id})
    assert held.held_at is not None
    assert session.state().control is None  # stop won over teleop too
    with pytest.raises(EvaluationError) as refused:
        await _http_start(runner, seeded, evaluation, session, "start-early-1")
    assert refused.value.error_code == "start_cancelled"


async def test_a_prepare_token_binds_the_robot_and_any_reload_makes_it_stale(
    session, runner, db_factory, seeded
) -> None:
    """Review r2 #11: an in-place reload between Prepare and Start invalidates the Prepare."""
    evaluation = await _prepared(session, runner, db_factory, seeded)
    token = (await runner.prepare_trial(seeded.project_id, evaluation.id, 0, session.id)).prepare_token
    await session.reload_environment()
    with pytest.raises(EvaluationError) as refused:
        await runner.start_trial(
            seeded.project_id, evaluation.id, 0, session.id, 0, request_id="start-reload-1", prepare_token=token
        )
    assert refused.value.error_code == "model_not_ready"
    assert session.state().control is None


async def test_start_recovery_never_claims_a_hold_it_did_not_get(
    session, runner, db_factory, seeded, monkeypatch
) -> None:
    """Review r2 #8: the Start times out and the recovery hold fails: hold_unconfirmed, the trial stays Stopping…."""
    evaluation = await _prepared(session, runner, db_factory, seeded)
    monkeypatch.setattr(evaluation_runner, "START_BUDGET_S", 0.3)
    monkeypatch.setattr(evaluation_runner, "_START_GRACE_S", 0.2)

    async def never(_command):
        await asyncio.sleep(3600)

    async def no_receipt(*_args, **_kwargs):
        raise RuntimeError("the worker did not answer")

    session.start_model_episode = never
    session.hold = no_receipt
    with pytest.raises(EvaluationError) as refused:
        await _start(runner, seeded, evaluation, 0, session, 0)
    assert refused.value.error_code == "hold_unconfirmed"
    assert "holds" not in refused.value.message.replace("confirm it holds", "")
    live = runner.live(evaluation.id)
    assert live is not None and (live.phase, live.held_at) == ("stopping", None)  # kept, not let go
