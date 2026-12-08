"""Review #1-#3: a latched hold that late writers cannot move, a hold that needs no recorder, and held_at only
once the hold is applied (fresh, near, settled measurements)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest

from runtime_session.controls.base import RevocableStore
from runtime_session.store import ACTION, STATE
from schemas.evaluation import TrialScore
from tests.runtime_session.fixtures import FOLLOWER_ID, make_environment

from .test_runner import _evaluation, _go, _read, _until


class _Store:
    def __init__(self) -> None:
        self.writes: list[str] = []

    def write(self, key, _values, *, timestamp) -> None:
        self.writes.append(key)


def test_a_revoked_control_cannot_write() -> None:
    store = _Store()
    gate = RevocableStore(store)  # type: ignore[arg-type]
    gate.write(ACTION, [1.0], timestamp=0.0)
    gate.revoke()
    gate.write(ACTION, [2.0], timestamp=1.0)  # a model tick that returned after its control was stopped
    assert store.writes == [ACTION]


def _follower(session) -> np.ndarray:
    return session.store.read(STATE).value.copy()


async def test_a_latched_hold_ignores_late_actions_until_released(session) -> None:
    await session.load_environment(make_environment(leader=False))
    await _until(lambda: session.store.read(STATE) is not None)
    held = await asyncio.wait_for(session.hold(), 10)
    assert held.held_at is not None
    before = _follower(session)
    # A late writer (a model tick after its control stopped) points the arm far away.
    session.store.write(ACTION, before + 40.0, timestamp=time.monotonic())
    await asyncio.sleep(0.6)
    assert np.allclose(_follower(session), before, atol=1e-6)  # never moved: the hold is latched
    # A new control is granted: the worker follows action again, from the held target, not the stale write.
    await session.release_follower()
    await asyncio.sleep(0.3)
    assert np.allclose(_follower(session), before, atol=1e-6)
    session.store.write(ACTION, before + 5.0, timestamp=time.monotonic())
    await _until(lambda: np.allclose(_follower(session), before + 5.0, atol=0.01))


async def test_held_at_waits_for_fresh_measurements_after_the_hold(session, tmp_path: Path) -> None:
    """Review #3: a queued target is no proof; the feedback must be fresh, near the target and settled."""
    await session.load_environment(make_environment(leader=False))
    await _until(lambda: session.store.read(STATE) is not None)
    frozen = Path(f"{tmp_path / str(FOLLOWER_ID)}.jsonl.freeze")
    frozen.touch()  # the driver keeps answering, with its last (old) measurement: its feedback stalled
    holding = asyncio.create_task(session.hold())
    await asyncio.sleep(3.0)
    assert not holding.done()  # no held_at on stale feedback
    started = time.time()
    frozen.unlink()
    held = await asyncio.wait_for(holding, 10)
    assert held.held_at.timestamp() >= started


@pytest.mark.parametrize("stop", ["success", "abort"])
async def test_a_lost_recorder_never_stops_the_arm_from_holding(session, runner, db_factory, seeded, stop) -> None:
    """Review #2: the dataset worker died mid-trial; S and Esc still take the model off and hold the arm."""
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await _until(lambda: session.state().dataset.is_recording)
    await session._unload_dataset()  # what the session does when the dataset worker fails
    assert session.state().control is not None  # the model still drives
    if stop == "success":
        trial = await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
        assert (trial.status, trial.result) == ("scored", "success")
        assert trial.held_at is not None
    else:
        trial = await runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1)
        assert (trial.status, trial.aborts) == ("pending", 1)
    assert session.state().control is None
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    if stop == "success":
        stored = (await _read(db_factory, seeded, evaluation)).trials[0]
        assert stored.episode_index is None and "not saved" in stored.error  # no recording, but held


async def test_a_hold_is_confirmed_only_after_a_streak_longer_than_a_drivers_cache(session) -> None:
    """A driver may repeat cached states, freshly stamped, for up to 0.5 s when its bus drops replies (OpenArm's
    SocketCAN transport): only a settled streak longer than that confirms the hold."""
    from workers.robot_worker import HOLD_CONFIRM_S

    assert HOLD_CONFIRM_S > 0.5
    await session.load_environment(make_environment(leader=False))
    await _until(lambda: session.store.read(STATE) is not None)
    started = time.monotonic()
    await asyncio.wait_for(session.hold(), 10)
    assert time.monotonic() - started >= HOLD_CONFIRM_S


async def test_stop_latches_the_arm_before_waiting_for_the_session(session) -> None:
    """Review r2 #10: a dataset operation owns the session lock (or a control join is slow); the arm must stop at
    once, not after."""
    await session.load_environment(make_environment(leader=False))
    await _until(lambda: session.store.read(STATE) is not None)
    taken, release = asyncio.Event(), asyncio.Event()

    async def busy() -> None:
        async with session._lock:
            taken.set()
            await release.wait()

    hog = asyncio.create_task(busy())
    await taken.wait()
    before = _follower(session)
    holding = asyncio.create_task(session.hold())
    await asyncio.sleep(0.3)
    # The trajectory a control had published goes on being written; the latched worker ignores it.
    session.store.write(ACTION, before + 30.0, timestamp=time.monotonic())
    await asyncio.sleep(0.6)
    assert np.allclose(_follower(session), before, atol=1e-6)
    assert not holding.done()  # the receipt still waits for the session's own work
    release.set()
    await hog
    held = await asyncio.wait_for(holding, 10)
    assert held.held_at is not None
    assert np.allclose(_follower(session), before, atol=1e-6)
