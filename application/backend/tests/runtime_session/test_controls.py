from __future__ import annotations

import asyncio
import time
import uuid
from typing import TYPE_CHECKING

import pytest

from runtime_session.controls import TeleopControl, build_control
from runtime_session.controls.teleop import pass_follower
from runtime_session.leader_monitor import LeaderMonitor
from runtime_session.store import ACTION, STATE, FeatureSpec, Store
from schemas.runtime_session import TeleopControlConfig
from tests.workers.fake_robot import FakeRobot

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

JOINTS = ("shoulder_pan.pos", "gripper.pos")


@pytest.fixture
def store() -> Iterator[Store]:
    store = Store.create(FeatureSpec(JOINTS), uuid.uuid4().hex)
    store.write(STATE, [0.0, 10.0], timestamp=time.monotonic())
    yield store
    store.unlink()


def _leader(tmp_path: Path, joints: list[str] | None = None) -> FakeRobot:
    leader = FakeRobot(str(tmp_path / "leader"), joints or ["shoulder_pan", "gripper"], [5.0, 6.0])
    leader.connect()
    return leader


def test_teleop_commands_what_the_leader_measures(store: Store, tmp_path: Path) -> None:
    control = TeleopControl(store, _leader(tmp_path), TeleopControlConfig(grace_s=0))
    control.on_start()
    control.on_tick()
    action = store.read(ACTION)
    assert action.value.tolist() == [5.0, 6.0]
    assert action.timestamp <= time.monotonic() + 1 / control.hz  # due by the next reading


def test_teleop_commands_the_leader_due_at_the_end_of_the_grace_period(store: Store, tmp_path: Path) -> None:
    control = TeleopControl(store, _leader(tmp_path), TeleopControlConfig(grace_s=1.0))
    control.on_start()
    control.on_tick()
    # The leader's position, due once the grace period is over: the robot worker closes the gap over it.
    action = store.read(ACTION)
    assert action.value.tolist() == [5.0, 6.0]
    assert action.timestamp == pytest.approx(control.gate.delivered_at + 1.0)

    control.gate.delivered_at = time.monotonic() - 2.0  # past it: due one reading from now
    control.on_tick()
    assert store.read(ACTION).timestamp == pytest.approx(time.monotonic() + 1 / control.hz, abs=0.01)


async def test_every_start_of_teleop_has_its_own_grace_period(store: Store, tmp_path: Path) -> None:
    leader = _leader(tmp_path)
    for _ in range(2):
        async with TeleopControl(store, leader, TeleopControlConfig(grace_s=5.0)):
            await asyncio.sleep(0.05)
        # A fresh control is due at the end of its own grace period again.
        assert store.read(ACTION).timestamp > time.monotonic() + 4.0


def test_teleop_tells_a_leader_that_asks_where_the_follower_is(store: Store, tmp_path: Path) -> None:
    leader = _leader(tmp_path)
    seen: list[list[float]] = []
    leader.observe_follower = lambda positions: seen.append(list(positions))  # type: ignore[attr-defined]
    control = TeleopControl(store, leader, TeleopControlConfig(grace_s=0))
    control.on_start()
    control.on_tick()
    assert seen == [[0.0, 10.0], [0.0, 10.0]]  # the follower's measured joints, before each reading
    assert store.read(ACTION).value.tolist() == [5.0, 6.0]


def test_teleop_starts_a_leader_that_reads_only_once_it_knows_the_follower(store: Store, tmp_path: Path) -> None:
    leader = _leader(tmp_path)
    read = leader.get_observation
    seen: list[list[float]] = []

    def read_after_follower() -> object:
        if not seen:  # as the headset leader: it solves from the follower's joints
            msg = "The headset leader needs the follower's joints first"
            raise ConnectionError(msg)
        return read()

    leader.observe_follower = lambda positions: seen.append(list(positions))  # type: ignore[attr-defined]
    leader.get_observation = read_after_follower  # type: ignore[method-assign,assignment]
    control = TeleopControl(store, leader, TeleopControlConfig(grace_s=0))
    control.on_start()
    control.on_tick()
    assert store.read(ACTION).value.tolist() == [5.0, 6.0]


def test_teleop_gives_a_leader_that_takes_it_the_last_command(store: Store, tmp_path: Path) -> None:
    leader = _leader(tmp_path)
    seen: list[tuple[list[float], list[float] | None]] = []

    def observe(positions: object, commanded: object = None) -> None:
        seen.append((list(positions), None if commanded is None else list(commanded)))  # type: ignore[call-overload]

    leader.observe_follower = observe  # type: ignore[attr-defined]
    store.write(ACTION, [1.0, 2.0], timestamp=time.monotonic())
    control = TeleopControl(store, leader, TeleopControlConfig(grace_s=0))
    control.on_start()
    assert seen == [([0.0, 10.0], [1.0, 2.0])]  # a squeezed gripper starts from what it was told


def test_pass_follower_leaves_other_leaders_and_an_unread_follower_alone(tmp_path: Path) -> None:
    pass_follower(_leader(tmp_path), None)  # no observe_follower: nothing to do
    leader = _leader(tmp_path)
    seen: list[object] = []
    leader.observe_follower = seen.append  # type: ignore[attr-defined]
    empty = Store.create(FeatureSpec(JOINTS), uuid.uuid4().hex)
    try:
        pass_follower(leader, empty)  # the follower has not been read yet
        pass_follower(leader, None)
    finally:
        empty.unlink()
    assert seen == []


async def test_leader_monitor_reads_a_leader_that_needs_the_follower_first(store: Store, tmp_path: Path) -> None:
    leader = _leader(tmp_path)
    read = leader.get_observation
    seen: list[list[float]] = []

    def read_after_follower() -> object:
        if not seen:
            msg = "The headset leader needs the follower's joints first"
            raise ConnectionError(msg)
        return read()

    leader.observe_follower = lambda positions: seen.append(list(positions))  # type: ignore[attr-defined]
    leader.get_observation = read_after_follower  # type: ignore[method-assign,assignment]
    monitor = LeaderMonitor(hz=100.0)
    monitor.start(leader, store=lambda: store)
    try:
        for _ in range(100):
            if monitor.reading()[0] is not None:
                break
            await asyncio.sleep(0.01)
    finally:
        await monitor.stop()
    reading, _age = monitor.reading()
    assert reading == {"shoulder_pan.pos": 5.0, "gripper.pos": 6.0}
    assert seen[0] == [0.0, 10.0]


def test_teleop_refuses_a_leader_with_other_joints(store: Store, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="do not match"):
        TeleopControl(store, _leader(tmp_path, ["elbow", "gripper"]), TeleopControlConfig())


def test_teleop_needs_a_leader(store: Store) -> None:
    with pytest.raises(ValueError, match="leader arm"):
        build_control(TeleopControlConfig(), store, None)


async def test_a_control_runs_as_a_thread_until_stopped(store: Store, tmp_path: Path) -> None:
    async with TeleopControl(store, _leader(tmp_path), TeleopControlConfig()):
        await asyncio.sleep(0.1)
    first = store.read(ACTION).timestamp
    await asyncio.sleep(0.05)
    assert store.read(ACTION).timestamp == first  # stopped writing


async def test_teleop_starts_with_a_leader_whose_idle_connection_closed(store: Store, tmp_path: Path) -> None:
    """The simulation's virtual leader fails one read after idling, then connects again."""
    leader = _leader(tmp_path)
    read = leader.get_observation
    failures = iter([ConnectionError("Remote end closed connection without response")])

    def get_observation():
        if (error := next(failures, None)) is not None:
            raise error
        return read()

    leader.get_observation = get_observation  # type: ignore[method-assign]
    async with TeleopControl(store, leader, TeleopControlConfig(grace_s=0)) as control:
        await asyncio.sleep(0.1)
        assert not control.failure
    assert store.read(ACTION).value.tolist() == [5.0, 6.0]


def test_a_slow_first_reading_does_not_use_up_the_grace_period(store: Store, tmp_path: Path) -> None:
    leader = _leader(tmp_path)
    read = leader.get_observation

    def slow_read() -> object:
        time.sleep(0.2)
        return read()

    leader.get_observation = slow_read  # type: ignore[method-assign,assignment]
    control = TeleopControl(store, leader, TeleopControlConfig(grace_s=1.0))
    before = time.monotonic()
    control.on_start()
    control.on_tick()
    assert control.gate.delivered_at - before >= 0.4  # the grace period starts with the first delivered command
