"""End session: a forced teardown that does not wait for a stuck stop, and what it leaves on the trial."""

from __future__ import annotations

import asyncio

import pytest

from api import runtime_sessions
from api.runtime_sessions import end_runtime_session
from exceptions import BaseException as StudioError
from exceptions import ResourceNotFoundError, RuntimeSessionCommandError
from schemas.evaluation import TrialScore
from tests.runtime_session.fixtures import make_environment

from .test_runner import _evaluation, _go, _read, _until


def read_next(evaluation) -> int | None:
    return evaluation.next_trial


async def _stuck(session) -> asyncio.Task[None]:
    """Hold the session's lock forever, as a hold_and_save stuck on a robot that never answers."""
    taken = asyncio.Event()

    async def hog() -> None:
        async with session._lock:
            taken.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(hog())
    await taken.wait()
    return task


@pytest.mark.parametrize("stop", ["abort", "success"])
async def test_end_session_frees_a_stuck_stop_and_writes_the_trial_off(
    session, runner, registry, db_factory, seeded, stop
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await _until(lambda: session.state().dataset.is_recording)
    hog = await _stuck(session)
    if stop == "abort":
        stopping = asyncio.create_task(runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1))
    else:
        stopping = asyncio.create_task(
            runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
        )
    await _until(lambda: runner.live(evaluation.id).phase == "stopping")
    await asyncio.sleep(0.5)
    assert not stopping.done()  # stuck: Stopping… on the run page

    ended = await end_runtime_session(session.id, registry)
    assert ended.ended_at is not None
    assert session.finished.is_set()
    assert registry.get(session.id) is None
    trial = await asyncio.wait_for(stopping, 10)
    hog.cancel()
    stored = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert stored.episode_index is None  # No recording
    if stop == "abort":
        # Ended without a result: stopped once, and pending again so Resume runs it.
        assert (trial.status, stored.status, stored.result, stored.aborts) == ("pending", "pending", None, 1)
        assert read_next(await _read(db_factory, seeded, evaluation)) == 0
    else:
        assert (stored.status, stored.result) == ("scored", "success")  # the result given stands
    assert runner.live(evaluation.id) is None
    with pytest.raises(ResourceNotFoundError):
        await end_runtime_session(session.id, registry)


async def test_a_worker_that_never_exits_is_504_not_a_false_success(session, registry, monkeypatch) -> None:
    await session.load_environment(make_environment())
    release = asyncio.Event()
    unload = session._environment.unload

    async def never() -> None:
        await release.wait()
        await unload()

    session._environment.unload = never
    monkeypatch.setattr(runtime_sessions, "END_WITHIN_S", 0.5)
    with pytest.raises(StudioError) as refused:
        await end_runtime_session(session.id, registry)
    assert (refused.value.http_status, refused.value.error_code) == (504, "teardown_unconfirmed")
    assert not session.finished.is_set()
    # The client retries; once the worker exits, End session confirms.
    release.set()
    ended = await end_runtime_session(session.id, registry) if registry.get(session.id) else None
    await asyncio.wait_for(session.finished.wait(), 10)
    assert ended is None or ended.ended_at is not None


async def test_end_session_never_reports_success_while_a_robot_worker_is_still_exiting(
    session, registry, db_factory, seeded, monkeypatch
) -> None:
    """Review #4: the socket's teardown is mid-way (the follower still disconnecting); End session must not answer
    200 until that worker has exited, and the follower goes before the dataset's copy-back."""
    from runtime_session.dataset import Recording
    from runtime_session.environment import Environment

    from .test_runner import _dataset

    order: list[str] = []
    release = asyncio.Event()
    environment_exit, recording_exit = Environment.__aexit__, Recording.__aexit__

    async def slow_environment(self, *exc):
        order.append("environment")
        await release.wait()  # the robot worker parks the arm, slowly
        await environment_exit(self, *exc)

    async def recording(self, *exc):
        order.append("dataset")
        await recording_exit(self, *exc)

    monkeypatch.setattr(Environment, "__aexit__", slow_environment)
    monkeypatch.setattr(Recording, "__aexit__", recording)
    monkeypatch.setattr(runtime_sessions, "END_WITHIN_S", 0.5)
    # Patched before loading: an exit stack keeps the exit it saw at entry.
    await session.load_environment(make_environment())
    await session.load_dataset(_dataset(seeded))

    closing = asyncio.create_task(session.stop())  # the page went away: the normal teardown starts
    await _until(lambda: bool(order), within=20)
    assert order == ["environment"], order
    with pytest.raises(StudioError) as refused:
        await end_runtime_session(session.id, registry)
    assert (refused.value.http_status, refused.value.error_code) == (504, "teardown_unconfirmed")
    assert not session.finished.is_set()
    release.set()
    await asyncio.wait_for(closing, 30)
    assert session.finished.is_set()
    assert order == ["environment", "dataset"]  # the follower is secured before the copy-back


async def test_a_closing_session_clears_the_trial_only_once_its_teardown_is_confirmed(
    session, runner, db_factory, seeded, monkeypatch
) -> None:
    """Review #9 (runner): a closed session is not a stopped arm; live stays until its workers have exited."""
    from runtime_session.environment import Environment

    release = asyncio.Event()
    environment_exit = Environment.__aexit__

    async def slow_environment(self, *exc):
        await release.wait()
        await environment_exit(self, *exc)

    monkeypatch.setattr(Environment, "__aexit__", slow_environment)
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    closing = asyncio.create_task(session.stop())  # the page went away
    await _until(lambda: session.closed.is_set())
    stopping = asyncio.create_task(runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1))
    await asyncio.sleep(1.0)
    assert not stopping.done()
    read = await runner.refresh(seeded.project_id, await _read(db_factory, seeded, evaluation))
    assert read.live is not None and read.live.phase == "stopping"  # never cleared on "closed"
    release.set()
    trial = await asyncio.wait_for(stopping, 30)
    await closing
    assert (trial.status, trial.aborts) == ("pending", 1)
    assert runner.live(evaluation.id) is None


async def test_end_session_waits_for_an_environment_still_connecting(session, registry, monkeypatch) -> None:
    """Review r2 #3: End during an acquisition must not succeed before the acquired worker is released."""
    from runtime_session.environment import Environment

    connected = asyncio.Event()
    environment_enter = Environment.__aenter__

    async def slow_enter(self):
        await connected.wait()  # the follower waits for its device
        return await environment_enter(self)

    monkeypatch.setattr(Environment, "__aenter__", slow_enter)
    monkeypatch.setattr(runtime_sessions, "END_WITHIN_S", 0.5)
    loading = asyncio.create_task(session.load_environment(make_environment()))
    await asyncio.sleep(0.3)
    with pytest.raises(StudioError) as refused:
        await end_runtime_session(session.id, registry)
    assert refused.value.http_status == 504  # not before the connecting worker is released
    connected.set()
    with pytest.raises(RuntimeSessionCommandError) as closed:
        await loading
    assert closed.value.error_code == "session_closed"
    await asyncio.wait_for(session._until_finished(None), 30)
    assert session._environment.value is None  # never installed after close
    assert registry.get(session.id) is None


async def test_end_session_waits_for_an_old_follower_still_parking_in_a_reconnect(
    session, registry, monkeypatch
) -> None:
    """Review r3 #1: an in-place reconnect detached its devices and awaited their close (the follower parking);
    End saw an empty environment and confirmed while the old worker was still running."""
    from runtime_session.environment import Environment

    await session.load_environment(make_environment())
    parked = asyncio.Event()
    parking = asyncio.Event()
    close = Environment._close

    async def slow_park(self, devices):
        parking.set()
        await parked.wait()  # the old follower is still driving to its park pose
        await close(self, devices)

    monkeypatch.setattr(Environment, "_close", slow_park)
    monkeypatch.setattr(runtime_sessions, "END_WITHIN_S", 0.5)
    reconnecting = asyncio.create_task(session.reload_environment())
    await asyncio.wait_for(parking.wait(), 10)
    with pytest.raises(StudioError) as refused:
        await end_runtime_session(session.id, registry)
    assert refused.value.http_status == 504  # not while the old follower's worker has not exited
    assert not session.finished.is_set()
    parked.set()
    with pytest.raises(Exception):
        await asyncio.wait_for(reconnecting, 30)
    await asyncio.wait_for(session._until_finished(None), 30)
    assert session._environment.value is None
    assert registry.get(session.id) is None


async def test_end_session_joins_a_model_still_loading(session, registry, monkeypatch) -> None:
    """Review r4 (r3 #1): a model candidate is acquired outside the slots; End cancels its load and waits for its
    worker to exit."""
    import contextlib
    from types import SimpleNamespace
    from uuid import uuid4

    from schemas.model import Model

    await session.load_environment(make_environment())
    entered, exited = asyncio.Event(), asyncio.Event()

    @contextlib.asynccontextmanager
    async def slow_model(candidate):
        try:
            entered.set()
            await asyncio.Event().wait()  # minutes of loading
            yield candidate
        finally:
            await asyncio.sleep(0.5)  # the worker takes a while to exit
            exited.set()

    monkeypatch.setattr(session, "_process_model", lambda *_a, **_k: SimpleNamespace())
    monkeypatch.setattr(session, "_leased_model", slow_model)
    model = Model.model_construct(id=uuid4(), name="pi05")
    loading = asyncio.create_task(session.load_model(model, "torch", "cpu"))
    await asyncio.wait_for(entered.wait(), 10)
    await end_runtime_session(session.id, registry)
    assert exited.is_set()  # End confirmed only once the candidate's worker was gone
    with pytest.raises(BaseException):
        await loading
