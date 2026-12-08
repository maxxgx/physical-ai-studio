from __future__ import annotations

import asyncio
import contextlib
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest

from exceptions import RuntimeSessionCommandError
from runtime_session.slot import Slot

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@asynccontextmanager
async def _part(log: list[str], name: str, *, fail: bool = False) -> AsyncIterator[str]:
    log.append(f"enter {name}")
    if fail:
        raise RuntimeError("would not connect")
    try:
        yield name
    finally:
        log.append(f"exit {name}")


async def test_load_holds_the_value_until_unload() -> None:
    log: list[str] = []
    slot: Slot[str] = Slot("environment")
    assert await slot.load(_part(log, "bench")) == "bench"
    assert slot.value == slot.require("load one") == "bench"
    await slot.unload()
    await slot.unload()  # a no-op when empty
    assert slot.value is None
    assert log == ["enter bench", "exit bench"]


async def test_one_at_a_time_and_require_says_what_to_do() -> None:
    slot: Slot[str] = Slot("environment")
    with pytest.raises(RuntimeSessionCommandError, match="Load an environment first") as missing:
        slot.require("Load an environment first.")
    assert missing.value.error_code == "no_environment"
    await slot.load(_part([], "bench"))
    with pytest.raises(RuntimeSessionCommandError) as twice:
        await slot.load(_part([], "other"))
    assert twice.value.error_code == "environment_already_loaded"


async def test_a_failed_load_leaves_the_slot_empty() -> None:
    slot: Slot[str] = Slot("environment")
    with pytest.raises(RuntimeError):
        await slot.load(_part([], "bench", fail=True))
    assert slot.value is None
    assert await slot.load(_part([], "bench")) == "bench"


@asynccontextmanager
async def _slow_part(log: list[str], name: str, enter: asyncio.Event, leave: asyncio.Event) -> AsyncIterator[str]:
    log.append(f"enter {name}")
    await enter.wait()  # a worker waiting for its device to be ready
    try:
        yield name
    finally:
        await leave.wait()
        log.append(f"exit {name}")


async def test_a_cancelled_unload_never_disables_later_unloads() -> None:
    """Review r2 #9: the first unload's waiter is cancelled while the release is outstanding."""
    log: list[str] = []
    slot: Slot[str] = Slot("control")
    leave = asyncio.Event()
    ready = asyncio.Event()
    ready.set()
    await slot.load(_slow_part(log, "first", ready, leave))
    waiter = asyncio.create_task(slot.unload())
    await asyncio.sleep(0.05)
    waiter.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await waiter
    leave.set()
    await asyncio.sleep(0.05)
    await slot.load(_part(log, "second"))
    await slot.unload()
    assert slot.value is None
    assert log == ["enter first", "exit first", "enter second", "exit second"]


async def test_an_unload_waits_for_a_part_still_being_acquired_and_releases_it() -> None:
    """Review r2 #3: a forced End must not miss a worker still waiting for its device."""
    log: list[str] = []
    slot: Slot[str] = Slot("environment")
    enter, leave = asyncio.Event(), asyncio.Event()
    leave.set()
    loading = asyncio.create_task(slot.load(_slow_part(log, "bench", enter, leave)))
    await asyncio.sleep(0.05)
    slot.seal()  # the session closes while the environment connects
    unloading = asyncio.create_task(slot.unload())
    await asyncio.sleep(0.1)
    assert not unloading.done()  # it waits for the acquisition rather than reporting an empty slot
    enter.set()
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await loading
    assert refused.value.error_code == "session_closed"
    await unloading
    assert slot.value is None
    assert log == ["enter bench", "exit bench"]  # never installed after close; released before unload returned
    with pytest.raises(RuntimeSessionCommandError):
        await slot.load(_part(log, "again"))


async def test_a_worker_killed_but_still_alive_is_unconfirmed() -> None:
    from workers.base import ProcessWorker, WorkerExitUnconfirmedError

    class Stuck:
        name = "RobotWorker-stuck"

        def kill(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            pass

        def is_alive(self) -> bool:
            return True  # in the kernel's hands: a timed join proves nothing

    with pytest.raises(WorkerExitUnconfirmedError):
        ProcessWorker._kill(Stuck())  # type: ignore[arg-type]
