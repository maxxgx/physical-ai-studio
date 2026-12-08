"""End session: a forced teardown that does not wait for a stuck stop, and what it leaves on the trial."""

from __future__ import annotations

import asyncio

import pytest

from api import runtime_sessions
from api.runtime_sessions import end_runtime_session
from exceptions import BaseException as StudioError
from exceptions import ResourceNotFoundError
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
