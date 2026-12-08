"""The hold is acknowledged by the robot worker itself: a frozen worker never reads "held"."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import signal
import time

import pytest

from schemas.evaluation import TrialScore
from tests.runtime_session.fixtures import FOLLOWER_ID, make_environment

from .test_runner import _evaluation, _go, _read, _until


def _follower_pid() -> int:
    (worker,) = [child for child in mp.active_children() if child.name == f"RobotWorker-{FOLLOWER_ID}"]
    assert worker.pid is not None
    return worker.pid


@pytest.mark.parametrize("stop", ["abort", "success"])
async def test_a_frozen_robot_worker_never_reads_held(session, runner, db_factory, seeded, stop) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await _until(lambda: session.state().dataset.is_recording)
    pid = _follower_pid()
    helds = []
    hold = session.hold

    async def recording(*args, **kwargs):
        helds.append(await hold(*args, **kwargs))
        return helds[-1]

    session.hold = recording
    os.kill(pid, signal.SIGSTOP)  # as kill -STOP in the E2E: the worker neither moves nor answers
    try:
        if stop == "abort":
            stopping = asyncio.create_task(runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1))
        else:
            stopping = asyncio.create_task(
                runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
            )
        await _until(lambda: runner.live(evaluation.id).phase == "stopping")
        await asyncio.sleep(3.0)  # longer than one ask: the session asks again, never assumes
        live = runner.live(evaluation.id)
        assert (live.phase, live.held_at) == ("stopping", None)
        assert not stopping.done()
        read = await runner.refresh(seeded.project_id, await _read(db_factory, seeded, evaluation))
        assert (read.live.phase, read.live.held_at, read.trials[0].held_at) == ("stopping", None, None)
        resumed = time.time()
    finally:
        os.kill(pid, signal.SIGCONT)
    trial = await asyncio.wait_for(stopping, 30)
    (held,) = helds
    assert held.held_at.timestamp() >= resumed - 0.5  # stamped on the worker's answer, after it woke
    if stop == "success":
        assert trial.held_at == held.held_at
