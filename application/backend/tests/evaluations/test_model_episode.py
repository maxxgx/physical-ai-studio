"""The session's own model episode: the episode opens, then the model takes over, in one step; it holds before saving.

Fake devices, a fake model worker and a fake dataset worker that logs what it records (as in ``test_runner.py``).
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from exceptions import RuntimeSessionCommandError
from runtime_session.bus import command_key
from runtime_session.session import EPISODE_ENDED
from schemas.runtime_session import (
    EpisodeEnded,
    ExpectedModel,
    HeldReply,
    HoldAndSaveCommand,
    ModelControlConfig,
    StartModelEpisodeCommand,
)
from services.dataset_service import DatasetService
from services.model_service import ModelService
from tests.runtime_session.fixtures import make_environment
from tests.workers.fake_dataset import recording_log

from .test_runner import _dataset, _until

if TYPE_CHECKING:
    from runtime_session.session import RuntimeSession

    from .conftest import Seeded

TASK = "Put the battery in the blue box"


async def _ready(session: RuntimeSession, db_factory, seeded: Seeded) -> None:
    """The environment (with a leader), the dataset and model F loaded: what Prepare leaves behind."""
    await session.load_environment(make_environment())
    async with db_factory() as db:
        dataset = await DatasetService(db).get_dataset_by_id(seeded.dataset_id)
        model = await ModelService(db).get_model_by_id(seeded.model_ids[0])
    await session.load_dataset(dataset)
    await session.load_model(model, "torch", "cpu")


def _start(seeded: Seeded, episode_id: str = "eval-1", **expect: Any) -> StartModelEpisodeCommand:
    return StartModelEpisodeCommand(
        dataset_id=seeded.dataset_id,
        episode_id=episode_id,
        task=TASK,
        control=ModelControlConfig(task=TASK, hz=50, grace_s=0),
        expect=ExpectedModel(model_id=seeded.model_ids[0], backend="torch", device="cpu", **expect),
    )


def _events(seeded: Seeded) -> list[str]:
    return [event["event"] for event in recording_log(Path(_dataset(seeded).path) / "recording.jsonl")]


async def test_the_episode_opens_before_the_model_takes_over_with_one_reply(session, db_factory, seeded) -> None:
    await _ready(session, db_factory, seeded)
    order: list[tuple[str, bool]] = []
    open_episode, load = session._open_model_episode, session._control.load

    async def opening(command):
        token = await open_episode(command)
        order.append(("episode", session._control.value is None))
        return token

    async def loading(manager):
        status = await session.bus.request("rpc/dataset/status", _Empty(), _Status, timeout=5)
        order.append(("control", status.is_recording))
        return await load(manager)

    session._open_model_episode = opening
    session._control.load = loading
    before = time.time()
    reply = await session.start_model_episode(_start(seeded))
    assert order == [
        ("episode", True),
        ("control", True),
    ]  # nothing drove while it opened; it records as the model loads
    assert reply.model.model_id == seeded.model_ids[0]
    assert (reply.model.backend, reply.model.device) == ("torch", "cpu")
    assert reply.start_token
    assert reply.control_acked_at.timestamp() >= before
    state = session.state()
    assert state.control == ModelControlConfig(task=TASK, hz=50, grace_s=0)
    await _until(lambda: session.state().dataset.is_recording)


@pytest.mark.parametrize(
    "expect",
    [{"variant": "int8"}, {"device": "GPU"}, {"backend": "onnx"}],
)
async def test_another_model_than_expected_is_refused_before_anything_opens(
    session, db_factory, seeded, expect
) -> None:
    await _ready(session, db_factory, seeded)
    command = _start(seeded)
    command.expect = command.expect.model_copy(update=expect)
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.start_model_episode(command)
    assert refused.value.error_code == "model_mismatch"
    await asyncio.sleep(0.3)
    assert session.state().control is None
    assert not session.state().dataset.is_recording
    assert "first_frame" not in _events(seeded)


async def test_a_control_that_fails_discards_the_episode_by_token_and_holds(session, db_factory, seeded) -> None:
    await _ready(session, db_factory, seeded)

    @asynccontextmanager
    async def failing(_config, _environment):
        raise ValueError("the model worker died")
        yield  # pragma: no cover

    session._watched_control = failing
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.start_model_episode(_start(seeded))
    assert refused.value.error_code == "control_start_failed"
    assert session.state().control is None
    await _until(lambda: "discard" in _events(seeded))
    assert not session.state().dataset.is_recording
    assert "save" not in _events(seeded)


async def test_an_episode_that_does_not_open_never_hands_over(session, db_factory, seeded) -> None:
    await _ready(session, db_factory, seeded)
    loads: list[object] = []

    async def failing(_command):
        raise RuntimeSessionCommandError("disk full", error_code="episode_start_failed")

    async def loading(manager):
        loads.append(manager)

    session._open_model_episode = failing
    session._control.load = loading
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.start_model_episode(_start(seeded))
    assert refused.value.error_code == "episode_start_failed"
    assert loads == []
    assert session.state().control is None


async def test_hold_comes_strictly_before_the_save_and_teleop_never_engages(session, db_factory, seeded) -> None:
    await _ready(session, db_factory, seeded)
    await session.start_model_episode(_start(seeded))
    await _until(lambda: session.state().dataset.is_recording)
    await asyncio.sleep(0.3)  # some frames
    (Path(_dataset(seeded).path) / "slow_save").write_text("1.5")

    held, saving = await session.hold_and_end(seeded.dataset_id, "eval-1", save=True)
    assert isinstance(held, HeldReply)
    # Held: nothing drives (not the leader either), and the episode is still open, not discarded.
    assert session.state().control is None
    assert not saving.done()
    assert "save" not in _events(seeded) and "discard" not in _events(seeded)
    assert session.state().dataset.is_recording
    ended = await saving
    assert (ended.saved, ended.error, ended.episode_id) == (True, None, "eval-1")
    assert ended.episodes_recorded == 1
    assert _events(seeded)[-1] == "save"
    assert session.state().control is None


async def test_hold_and_save_over_the_bus_replies_on_the_hold_then_says_the_save_is_done(
    session, db_factory, seeded
) -> None:
    await _ready(session, db_factory, seeded)
    await session.bus.request(command_key("start_model_episode"), _start(seeded, "eval-2"), dict, timeout=30)
    await _until(lambda: session.state().dataset.is_recording)
    with session.bus.subscribe(EPISODE_ENDED, EpisodeEnded) as ended:
        command = HoldAndSaveCommand(dataset_id=seeded.dataset_id, episode_id="eval-2")
        held = await session.bus.request(command_key("hold_and_save"), command, HeldReply, timeout=30)
        assert held.held_at is not None
        done = await asyncio.wait_for(ended.next(), 30)
    assert (done.saved, done.episode_id) == (True, "eval-2")


async def test_hold_and_discard_discards_after_the_hold(session, db_factory, seeded) -> None:
    await _ready(session, db_factory, seeded)
    await session.start_model_episode(_start(seeded, "eval-3"))
    await _until(lambda: session.state().dataset.is_recording)
    _held, discarding = await session.hold_and_end(seeded.dataset_id, "eval-3", save=False)
    ended = await discarding
    assert (ended.saved, ended.error) == (False, None)
    assert _events(seeded)[-1] == "discard"
    assert session.state().control is None


from pydantic import BaseModel  # noqa: E402 - small bus messages for the order test


class _Empty(BaseModel):
    pass


class _Status(BaseModel):
    is_recording: bool
