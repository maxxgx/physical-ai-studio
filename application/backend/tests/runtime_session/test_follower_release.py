"""Releasing the follower's arm for posing by hand, holding it again, and moving it home (the Stream Deck's)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from exceptions import RuntimeSessionCommandError
from runtime_session.bus import command_key
from runtime_session.store import ACTION, STATE
from schemas.runtime_session import (
    CommandDone,
    MoveFollowerHomeCommand,
    ReleaseFollowerCommand,
    StateMessage,
    TeleopControlConfig,
)
from tests.workers.fake_robot import FakeReleasableRobot, FakeRobot, sent_actions

from .fixtures import FOLLOWER_ID, JOINTS, make_environment, subscribe_events


@pytest.fixture
def robot_factory(mock_robot_client_factory, tmp_path):
    """The follower can be released by hand; the leader is a plain fake at [5, 6]."""

    async def build(robot, _port_finder):
        log = str(tmp_path / f"{robot.id}.jsonl")
        if robot.id == FOLLOWER_ID:
            return FakeReleasableRobot(log, JOINTS, [1.0, 2.0]), object()
        return FakeRobot(log, JOINTS, [5.0, 6.0]), object()

    mock_robot_client_factory.build_robot_driver = AsyncMock(side_effect=build)
    return mock_robot_client_factory


def _log(tmp_path: Path) -> Path:
    return tmp_path / f"{FOLLOWER_ID}.jsonl"


async def _until(condition, within: float = 5.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        assert time.monotonic() < deadline, "condition never held"
        await asyncio.sleep(0.02)


async def _loaded(new_session):
    session = await new_session()
    await session.load_environment(make_environment(cameras=0))
    await _until(lambda: session.store.read(STATE) is not None)
    return session


def release(released: bool) -> ReleaseFollowerCommand:
    return ReleaseFollowerCommand(request_id="t", released=released)


async def test_a_released_arm_is_left_alone_and_held_again_where_it_was_posed(new_session, tmp_path) -> None:
    session = await _loaded(new_session)
    log = _log(tmp_path)
    try:
        await session.release_follower(release(True))
        assert session.state().follower.released == ["all"]
        sent = len(sent_actions(log))
        Path(f"{log}.pose").write_text(json.dumps([40.0, 2.0]))  # moved by hand
        await _until(lambda: session.store.read(STATE).value.tolist() == [40.0, 2.0])
        await asyncio.sleep(0.1)
        assert len(sent_actions(log)) == sent  # nothing sent while released

        await session.set_control(None)  # the page's HOLD does not stiffen a released arm
        assert session.state().follower.released == ["all"]
        await asyncio.sleep(0.1)
        assert len(sent_actions(log)) == sent

        await session.release_follower(release(False))
        assert session.state().follower.released == []
        await _until(lambda: len(sent_actions(log)) > sent)
        first = sent_actions(log)[sent]["action"]
        assert first[0] == pytest.approx(40.0)  # held where it was posed, not pulled back to 1
        assert first[1] == pytest.approx(2.0)  # the gripper too: held where it was left by hand
        assert session.store.read(ACTION).value.tolist()[0] == pytest.approx(40.0)
    finally:
        await session.stop()


async def test_release_is_refused_while_something_drives_and_controls_are_refused_while_released(
    new_session,
) -> None:
    session = await _loaded(new_session)
    try:
        await session.set_control(TeleopControlConfig(hz=50, grace_s=0.2))
        with pytest.raises(RuntimeSessionCommandError, match="drives the follower"):
            await session.release_follower(release(True))
        await session.set_control(None)

        await session.release_follower(release(True))
        with pytest.raises(RuntimeSessionCommandError, match="released") as refused:
            await session.set_control(TeleopControlConfig(hz=50, grace_s=0.2))
        assert refused.value.error_code == "follower_released"
        for refusal in (session.reload_environment(), session.unload_environment()):
            with pytest.raises(RuntimeSessionCommandError, match="released"):
                await refusal
        with pytest.raises(RuntimeSessionCommandError, match="released"):
            await session.move_follower_home(MoveFollowerHomeCommand(request_id="t", positions={"shoulder_pan": 5}))
    finally:
        await session.release_follower(release(False))
        await session.stop()


async def test_a_moving_arm_is_not_held_again(new_session, tmp_path) -> None:
    session = await _loaded(new_session)
    log = _log(tmp_path)
    try:
        await session.release_follower(release(True))
        Path(f"{log}.moving").touch()
        with pytest.raises(RuntimeSessionCommandError, match="still moves"):
            await session.release_follower(release(False))
        assert session.state().follower.released == ["all"]
        Path(f"{log}.moving").unlink()
        await session.release_follower(release(False))
        assert session.state().follower.released == []
    finally:
        await session.stop()


async def test_release_over_the_bus_as_the_deck_sends_it(new_session) -> None:
    session = await _loaded(new_session)
    events = subscribe_events(session)
    try:
        payload = json.dumps({"command": "release_follower", "request_id": "deck-1", "released": True})
        await session.bus.request(command_key("release_follower"), payload, CommandDone, timeout=5)
        async with asyncio.timeout(5):
            while not (
                isinstance(event := await events.next(), StateMessage) and event.data.follower.released == ["all"]
            ):
                pass
        unsided = json.dumps({"command": "release_follower", "request_id": "deck-2", "released": True, "side": "left"})
        with pytest.raises(Exception, match="no separate arms"):
            await session.bus.request(command_key("release_follower"), unsided, CommandDone, timeout=5)
    finally:
        await session.release_follower(release(False))
        await session.stop()


def home(position: float, lease_s: float = 0.6) -> MoveFollowerHomeCommand:
    return MoveFollowerHomeCommand(request_id="t", positions={"shoulder_pan": position}, speed=15.0, lease_s=lease_s)


async def test_home_moves_slowly_while_asked_and_arrives(new_session) -> None:
    session = await _loaded(new_session)
    store = session.store
    try:
        await session.move_follower_home(home(11.0))
        assert session.state().follower.homing
        began = time.monotonic()
        speeds = []
        last = (time.monotonic(), store.read(STATE).value[0])
        while session.state().follower.homing:
            await session.move_follower_home(home(11.0).model_copy(update={"renew": True}))  # held: renews the lease
            await asyncio.sleep(0.2)
            now = (time.monotonic(), store.read(STATE).value[0])
            speeds.append(abs(now[1] - last[1]) / (now[0] - last[0]))
            last = now
            assert time.monotonic() - began < 6
        assert store.read(STATE).value.tolist() == pytest.approx([11.0, 2.0], abs=1.6)
        assert store.read(ACTION).value[1] == 2.0  # the gripper never moves
        assert max(speeds) <= 15.0 * 1.2
        assert time.monotonic() - began >= 1.9  # never faster than two seconds
    finally:
        await session.stop()


async def test_home_stops_when_the_key_is_let_go_or_on_hold(new_session) -> None:
    session = await _loaded(new_session)
    store = session.store
    try:
        await session.move_follower_home(home(31.0, lease_s=0.3))
        await _until(lambda: not session.state().follower.homing, within=2)
        stopped = store.read(STATE).value[0]
        assert 1.0 < stopped < 31.0  # stopped on the way
        await asyncio.sleep(0.3)
        assert store.read(STATE).value[0] == pytest.approx(stopped, abs=0.5)  # and stays

        await session.move_follower_home(home(31.0, lease_s=2.0))
        await asyncio.sleep(0.3)
        await session.set_control(None)  # HOLD
        assert not session.state().follower.homing
        renewal = home(31.0).model_copy(update={"renew": True})
        with pytest.raises(RuntimeSessionCommandError, match="stopped"):  # a late renewal never restarts it
            await session.move_follower_home(renewal)
        assert not session.state().follower.homing
        held = store.read(STATE).value[0]
        await asyncio.sleep(0.4)
        assert store.read(STATE).value[0] == pytest.approx(held, abs=0.5)
    finally:
        await session.stop()


async def test_home_refuses_grippers_strangers_and_far_poses(new_session) -> None:
    session = await _loaded(new_session)
    try:
        refusals = {
            "gripper": {"gripper": 0.0},
            "no joint": {"elbow": 0.0},
            "Too far": {"shoulder_pan": 200.0},
        }
        for match, positions in refusals.items():
            with pytest.raises(RuntimeSessionCommandError, match=match):
                await session.move_follower_home(MoveFollowerHomeCommand(request_id="t", positions=positions))
        await session.set_control(TeleopControlConfig(hz=50, grace_s=0.2))
        with pytest.raises(RuntimeSessionCommandError, match="drives the follower"):
            await session.move_follower_home(home(5.0))
    finally:
        await session.stop()


async def test_an_unanswered_release_counts_every_arm_released(new_session, monkeypatch) -> None:
    session = await _loaded(new_session)
    try:

        async def silent(*_args, **_kwargs):
            raise TimeoutError

        with monkeypatch.context() as patched:
            patched.setattr(session.bus, "request", silent)
            with pytest.raises(RuntimeSessionCommandError, match="did not answer"):
                await session.release_follower(release(True))
        assert session.state().follower.released == ["unknown"]
        with pytest.raises(RuntimeSessionCommandError, match="released"):
            await session.set_control(TeleopControlConfig(hz=50, grace_s=0.2))
        await session.release_follower(release(False))  # the worker's answer is the truth again
        assert session.state().follower.released == []
    finally:
        await session.stop()


async def test_an_expired_lease_is_not_renewed(new_session) -> None:
    session = await _loaded(new_session)
    try:
        await session.move_follower_home(home(61.0, lease_s=0.2))
        homing = session._homing
        assert homing is not None
        homing.lease_until = time.monotonic() - 0.01  # as after a stall
        with pytest.raises(RuntimeSessionCommandError, match="stopped"):
            await session.move_follower_home(home(61.0).model_copy(update={"renew": True}))
        await _until(lambda: not session.state().follower.homing, within=2)
    finally:
        await session.stop()


async def test_a_release_that_fails_partway_counts_every_arm_released(new_session, tmp_path) -> None:
    session = await _loaded(new_session)
    log = _log(tmp_path)
    try:
        Path(f"{log}.broken").touch()
        with pytest.raises(RuntimeSessionCommandError, match="treat the arms as released"):
            await session.release_follower(release(True))
        assert session.state().follower.released == ["unknown"]
        Path(f"{log}.broken").unlink()
        await session.release_follower(release(False))
        assert session.state().follower.released == []
    finally:
        await session.stop()
