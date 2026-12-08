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
        await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id, 0)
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
    starting = asyncio.create_task(runner.start_trial(seeded.project_id, evaluation.id, 0, session.id, 0))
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
        await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id, 0)
    assert refused.value.error_code == "follower_stale"
    assert session.state().control is None
    assert (await _read(db_factory, seeded, evaluation)).trials[0].status == "pending"
