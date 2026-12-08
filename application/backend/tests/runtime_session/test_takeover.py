"""The leader monitor while the follower holds, the alignment the run page shows, and takeover once they match.

A fake reBot follower and leader: six arm joints in degrees and a gripper (seven channels).
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from api.runtime_ws import HEARTBEAT_S, _sample_store
from exceptions import RuntimeSessionCommandError
from schemas.runtime_session import TakeOverWhenAlignedCommand, TeleopControlConfig
from tests.runtime_session.fixtures import FOLLOWER_ID, LEADER_ID, make_environment
from tests.workers.fake_robot import FakeRobot

REBOT = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
FOLLOWER_START = [10.0, -40.0, 60.0, 5.0, 0.0, 90.0, -200.0]


class FakeReBot(FakeRobot):
    joint_units = ["deg"] * 7


@pytest.fixture
def robot_factory(mock_robot_client_factory, tmp_path):
    """The follower starts at FOLLOWER_START; the leader 14 degrees off on the shoulder (and its gripper open)."""

    async def build(robot, _port_finder):
        start = list(FOLLOWER_START)
        if robot.id == LEADER_ID:
            start[1] += 14.0
            start[6] = -20.0
        return FakeReBot(str(tmp_path / f"{robot.id}.jsonl"), REBOT, start), object()

    mock_robot_client_factory.build_robot_driver = AsyncMock(side_effect=build)
    return mock_robot_client_factory


async def _until(condition, within: float = 10.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        assert time.monotonic() < deadline, "condition never held"
        await asyncio.sleep(0.02)


async def _held(new_session, *, leader: bool = True):
    session = await new_session()
    await session.load_environment(make_environment(leader=leader))
    await _until(lambda: session.follower_reading()[0] is not None)
    if leader:
        await _until(lambda: session.leader_reading()[0] is not None)
    return session


def _move_leader(session, **joints: float) -> None:
    leader = session.leader
    for name, value in joints.items():
        leader._position[REBOT.index(name)] = value


def _command(within: float = 3.0) -> TakeOverWhenAlignedCommand:
    return TakeOverWhenAlignedCommand(request_id="", within_deg=within)


async def test_the_session_lists_seven_joints_and_aligns_on_the_six_arm_joints(new_session, fake_cameras) -> None:
    session = await _held(new_session)
    joints = session.state().environment.joints
    assert [(joint.name, joint.unit, joint.role) for joint in joints] == [
        *((f"{name}.pos", "deg", "arm") for name in REBOT[:6]),
        ("gripper.pos", "deg", "gripper"),
    ]
    alignment = session.alignment()
    assert (alignment.fresh, alignment.comparable) == (True, True)
    assert len(alignment.joints) == 7
    assert alignment.max_arm == pytest.approx(14.0)  # the gripper's 180 is listed, never gating
    lift = next(row for row in alignment.joints if row.name == "shoulder_lift.pos")
    assert (lift.delta, lift.move) == (pytest.approx(-14.0), "-")


async def test_takeover_engages_only_once_the_leader_matches_for_300_ms(new_session, fake_cameras) -> None:
    session = await _held(new_session)
    await session.take_over_when_aligned(_command())
    assert session.state().takeover.within_deg == 3.0
    await asyncio.sleep(0.8)
    assert session.state().control is None  # 14 degrees off: it waits, armed
    assert session.state().takeover is not None

    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 2.0)
    started = time.monotonic()
    await _until(lambda: session.state().control == TeleopControlConfig())
    assert time.monotonic() - started >= 0.3
    assert session.state().takeover is None
    # Teleop borrows the leader: the monitor stopped first.
    assert not session._leader_monitor.running
    assert session.leader_reading() == (None, None)


async def test_jitter_across_the_threshold_never_engages(new_session, fake_cameras) -> None:
    session = await _held(new_session)
    await session.take_over_when_aligned(_command())
    for step in range(12):
        _move_leader(session, shoulder_lift=FOLLOWER_START[1] + (2.5 if step % 2 == 0 else 3.5))
        await asyncio.sleep(0.12)
    assert session.state().control is None


async def test_a_stale_leader_disarms_and_refuses(new_session, fake_cameras) -> None:
    session = await _held(new_session)
    await session.take_over_when_aligned(_command())
    Path(f"{session.leader.log}.freeze").touch()  # the leader repeats its last reading, which ages
    await _until(lambda: session.state().takeover is None, within=5)
    assert session.state().control is None
    assert not session.alignment().fresh
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.take_over_when_aligned(_command())
    assert refused.value.error_code == "readings_stale"


async def test_takeover_is_refused_without_a_leader_or_while_something_drives(new_session, fake_cameras) -> None:
    alone = await _held(new_session, leader=False)
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await alone.take_over_when_aligned(_command())
    assert refused.value.error_code == "no_leader"
    await alone.stop()

    session = await _held(new_session)
    await session.set_control(TeleopControlConfig())
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.take_over_when_aligned(_command())
    assert refused.value.error_code == "not_held"
    # Back to hold: the monitor reads the leader again.
    await session.set_control(None)
    await _until(lambda: session.leader_reading()[0] is not None)


async def test_cancel_disarms_and_the_arm_stays_held(new_session, fake_cameras) -> None:
    session = await _held(new_session)
    await session.take_over_when_aligned(_command())
    await session.cancel_takeover()
    assert session.state().takeover is None
    _move_leader(session, shoulder_lift=FOLLOWER_START[1])
    await asyncio.sleep(0.6)
    assert session.state().control is None


class _Store:
    """A store whose joints never change."""

    def __init__(self) -> None:
        self.spec = SimpleNamespace(observations={})
        self.stamp = time.monotonic()

    def read(self, _key):
        return SimpleNamespace(timestamp=self.stamp, named_values=lambda: {"shoulder_pan": 1.0})


async def test_an_observation_goes_out_at_least_every_half_second_without_new_data() -> None:
    sent: list[float] = []

    class Socket:
        async def send_bytes(self, _data: bytes) -> None:
            sent.append(time.monotonic())

    session = SimpleNamespace(id="s", store=_Store(), leader_reading=lambda: (None, None), alignment=lambda: None)
    task = asyncio.create_task(_sample_store(Socket(), session, 20))
    await asyncio.sleep(1.8)
    task.cancel()
    gaps = np.diff(sent)
    assert len(sent) >= 4
    assert gaps.max() <= HEARTBEAT_S + 0.1


async def test_takeover_revalidates_at_handoff_after_waiting_for_the_lock(new_session, fake_cameras) -> None:
    """Review #11: the dwell passed while the session was busy; the leader left before the lock came free."""
    session = await _held(new_session)
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 1.0)  # aligned
    taken = asyncio.Event()
    release = asyncio.Event()

    async def busy() -> None:  # a dataset copy-back, say, owns the lock
        async with session._lock:
            taken.set()
            await release.wait()

    await session.take_over_when_aligned(_command())
    hog = asyncio.create_task(busy())
    await taken.wait()
    await asyncio.sleep(0.6)  # the dwell is long passed; the watcher waits for the lock
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 14.0)  # the operator moved the leader away
    await asyncio.sleep(0.2)
    release.set()
    await hog
    await asyncio.sleep(0.6)
    assert session.state().control is None  # never engaged on the old decision
    assert session.state().takeover is not None  # still armed: the dwell counts again
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 1.0)
    await _until(lambda: session.state().control == TeleopControlConfig())


async def test_release_and_hold_takes_the_arm_from_teleop_with_a_receipt(new_session, fake_cameras) -> None:
    """Coordinator r2 (Astra #7, backend): one operation that disarms, unloads teleop and returns a hold receipt,
    never behind dataset work."""
    from runtime_session.bus import command_key
    from schemas.runtime_session import HeldReply, ReleaseAndHoldCommand

    session = await _held(new_session)
    await session.take_over_when_aligned(_command())
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 1.0)
    await _until(lambda: session.state().control == TeleopControlConfig())
    taken, release = asyncio.Event(), asyncio.Event()

    async def busy() -> None:  # a dataset copy-back owns the session lock
        async with session._lock:
            taken.set()
            await release.wait()

    hog = asyncio.create_task(busy())
    await taken.wait()
    asking = asyncio.create_task(
        session.bus.request(
            command_key("release_and_hold"), ReleaseAndHoldCommand(request_id="1"), HeldReply, timeout=30
        )
    )
    await asyncio.sleep(0.5)
    # Latched at once: moving the leader no longer moves the arm, though teleop is still being unloaded.
    before = session.follower_reading()[0]
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 20.0)
    await asyncio.sleep(0.4)
    assert session.follower_reading()[0] == pytest.approx(before, abs=0.01)
    release.set()
    await hog
    held = await asyncio.wait_for(asking, 30)
    assert held.held_at is not None
    assert (session.state().control, session.state().takeover) == (None, None)


async def test_release_and_hold_without_a_receipt_is_hold_unconfirmed(new_session, fake_cameras) -> None:
    session = await _held(new_session)
    Path(f"{session.leader.log.replace(str(LEADER_ID), str(FOLLOWER_ID))}.freeze").touch()  # feedback stalls
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.release_and_hold(within=1.5)
    assert refused.value.error_code == "hold_unconfirmed"


async def test_a_leader_moved_during_the_handoff_work_never_takes_over(new_session, fake_cameras) -> None:
    """Review r2 #5: the leader moves away while the switch waits on the recorder; teleop must not engage."""
    session = await _held(new_session)
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 1.0)
    stop_recording = session._stop_recording
    moved = asyncio.Event()

    async def slow_recorder() -> None:
        if not moved.is_set():
            moved.set()
            _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 22.0)  # during the recorder query
            await asyncio.sleep(0.3)
        await stop_recording()

    session._stop_recording = slow_recorder
    before = session.follower_reading()[0]
    await session.take_over_when_aligned(_command())
    await _until(lambda: moved.is_set())
    await asyncio.sleep(1.0)
    assert session.state().control is None  # refused at the grant
    assert session.follower_reading()[0] == pytest.approx(before, abs=0.01)  # never moved toward 22 degrees
    assert session.state().takeover is not None  # armed again; the dwell counts again
    _move_leader(session, shoulder_lift=FOLLOWER_START[1] + 1.0)
    await _until(lambda: session.state().control == TeleopControlConfig())
