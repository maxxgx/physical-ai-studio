"""Review r3: leaving wins over motion, receipts are for the follower loaded now, and teleop's first command is
checked on fresh evidence from both arms."""

from __future__ import annotations

import asyncio
import datetime
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from exceptions import RuntimeSessionCommandError
from runtime_session.controls.base import RevocableStore
from schemas.runtime_session import HoldReceipt, TeleopControlConfig
from tests.runtime_session.test_takeover import (  # noqa: F401 - the fixture
    FOLLOWER_START,
    _command,
    _held,
    _move_leader,
    _until,
    robot_factory,
)


async def test_a_departure_blocks_a_takeover_already_waiting_for_the_lock(new_session, fake_cameras) -> None:
    """r3 #4: Finish early holds; a takeover the page armed meanwhile must not hand the arm back to the leader."""
    session = await _held(new_session)
    taken, release = asyncio.Event(), asyncio.Event()

    async def busy() -> None:
        async with session._lock:
            taken.set()
            await release.wait()

    await session.take_over_when_aligned(_command())
    hog = asyncio.create_task(busy())
    await taken.wait()
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 1.0)  # aligned: the watcher waits for the lock
    await asyncio.sleep(0.6)
    leaving = asyncio.create_task(session.release_and_hold())
    await asyncio.sleep(0.1)
    release.set()
    await hog
    held = await asyncio.wait_for(leaving, 30)
    assert held.held_at is not None
    await asyncio.sleep(1.0)
    assert (session.state().control, session.state().takeover, session.state().departing) == (None, None, True)
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.take_over_when_aligned(_command())
    assert refused.value.error_code == "session_departing"
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.set_control(TeleopControlConfig())
    assert refused.value.error_code == "session_departing"
    session.resume()  # back on the run page: driving is allowed again
    await session.take_over_when_aligned(_command())
    await _until(lambda: session.state().control == TeleopControlConfig())


async def test_a_receipt_from_before_a_release_is_not_a_hold(new_session, fake_cameras, monkeypatch) -> None:
    """r3 #5: a receipt is for the current latch; a release (new control) meanwhile makes it worthless."""
    session = await _held(new_session)

    async def stale_receipt(robot_id):
        await asyncio.sleep(0.3)  # answered after the hold took the lock and unloaded
        session._releases += 1  # a new control was granted after the worker's answer
        return HoldReceipt(held_at=datetime.datetime.now(tz=datetime.UTC), robot_id=str(robot_id), latch=1)

    monkeypatch.setattr(session, "_robot_holds", stale_receipt)
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.hold()
    assert refused.value.error_code == "hold_superseded"


async def test_a_hold_that_waited_through_a_swap_latches_the_follower_loaded_now(
    new_session, fake_cameras, monkeypatch
) -> None:
    """r3 #5: the environment was reloaded while the hold waited for the lock: the receipt is asked again, of the
    follower loaded now, never A's answer for B."""
    session = await _held(new_session)
    asked: list[int] = []
    robot_holds = session._robot_holds

    async def counted(robot_id):
        asked.append(session._epoch)
        return await robot_holds(robot_id)

    monkeypatch.setattr(session, "_robot_holds", counted)
    taken, release = asyncio.Event(), asyncio.Event()

    async def busy() -> None:
        async with session._lock:
            taken.set()
            await release.wait()

    hog = asyncio.create_task(busy())
    await taken.wait()
    swapping = asyncio.create_task(session.reload_environment())  # queued first: B connects before the hold runs
    await asyncio.sleep(0.1)
    holding = asyncio.create_task(session.hold())
    await asyncio.sleep(0.3)
    release.set()
    await hog
    await asyncio.wait_for(swapping, 30)
    held = await asyncio.wait_for(holding, 30)
    assert held.held_at is not None
    assert len(asked) == 2 and asked[1] > asked[0]  # asked again, of the follower now loaded


async def test_the_worker_refuses_to_hold_for_another_robot(new_session, fake_cameras) -> None:
    session = await _held(new_session)
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session._robot_holds(uuid4())
    assert refused.value.error_code == "follower_changed"


async def test_a_manual_takeover_refuses_a_jump_larger_than_confirmed(new_session, fake_cameras) -> None:
    """r3 #9: confirmed for 4 degrees; the leader moved to 22 meanwhile."""
    session = await _held(new_session)
    before = session.follower_reading()[0]
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 22.0)
    generation = session.state().environment_generation
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.set_control(TeleopControlConfig(), within_deg=4.0, environment_generation=generation)
    assert refused.value.error_code == "takeover_bound_exceeded"
    assert session.state().control is None
    await asyncio.sleep(0.3)
    assert session.follower_reading()[0] == pytest.approx(before, abs=0.01)
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.set_control(TeleopControlConfig(), within_deg=30.0, environment_generation=generation + 1)
    assert refused.value.error_code == "environment_mismatch"
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 2.0)
    await session.set_control(TeleopControlConfig(), within_deg=4.0, environment_generation=generation)
    assert session.state().control == TeleopControlConfig()


async def test_a_stale_leader_sample_never_passes_the_first_command_check(new_session, fake_cameras) -> None:
    """r3 #10: an eight-second-old leader sample, written now, is not fresh evidence."""
    session = await _held(new_session)
    reading = np.asarray(list(session.follower_reading()[0].values()))
    assert session._teleop_refusal(reading, time.monotonic(), 3.0) is None
    assert session._teleop_refusal(reading, time.monotonic() - 8.0, 3.0) == "readings_stale"
    assert session._teleop_refusal(reading, None, 3.0) == "readings_stale"
    gate = RevocableStore(SimpleNamespace(write=lambda *_a, **_k: None))
    gate.shut()
    gate.write("action", reading, timestamp=time.monotonic(), observed_at=time.monotonic() - 8.0)
    assert gate.held_back is not None and time.monotonic() - gate.held_back.observed_at > 7.0


async def test_no_checked_first_write_in_time_refuses_the_takeover(new_session, fake_cameras) -> None:
    """r3 #10: a timeout waiting for the first checked write never announces a takeover."""
    session = await _held(new_session)
    reading = list(session.follower_reading()[0].values())
    gate = RevocableStore(SimpleNamespace(write=lambda *_a, **_k: None))
    gate.shut()
    gate.write("action", reading, timestamp=time.monotonic(), observed_at=time.monotonic())
    gate.held_back = gate.held_back._replace(written_at=time.monotonic() + 1.0)  # after the load below
    control = SimpleNamespace(gate=gate)  # never writes again once granted
    refusal = await session._grant_teleop(control, 3.0)
    assert refusal == "readings_stale"
    assert gate.revoked


async def test_a_timed_out_release_and_hold_never_leaves_the_lock_taken(new_session, fake_cameras) -> None:
    """r3 #14: the hold's queued lock acquisition outlived the timeout and took the lock for nobody."""
    session = await _held(new_session)
    taken, release = asyncio.Event(), asyncio.Event()

    async def busy() -> None:
        async with session._lock:
            taken.set()
            await release.wait()

    hog = asyncio.create_task(busy())
    await taken.wait()
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.release_and_hold(within=0.5)
    assert refused.value.error_code == "hold_unconfirmed"
    release.set()
    await hog
    await asyncio.sleep(0.1)
    assert not session._lock.locked()
    session.resume()
    await asyncio.wait_for(session.set_control(None), 5)  # the session still takes commands
