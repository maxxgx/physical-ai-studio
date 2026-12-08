"""A model load never holds the session's lock while it loads: holds, stops and takeovers answer meanwhile."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

import pytest

from exceptions import RuntimeSessionCommandError
from schemas.runtime_session import TakeOverWhenAlignedCommand
from services.model_service import ModelService
from tests.runtime_session.fixtures import make_environment


async def _slow_load(session, db_factory, seeded):
    """Start loading model F, held at its slowest point until the returned event is set."""
    release = asyncio.Event()

    @asynccontextmanager
    async def slow(candidate):
        await release.wait()  # as a model compiling onto its device for minutes
        yield candidate

    session._leased_model = slow
    async with db_factory() as db:
        model = await ModelService(db).get_model_by_id(seeded.model_ids[0])
    loading = asyncio.create_task(session.load_model(model, "torch", "cpu"))
    await asyncio.sleep(0.3)
    assert not loading.done()
    return release, loading


async def test_commands_answer_while_a_model_loads(session, db_factory, seeded) -> None:
    await session.load_environment(make_environment(leader=False))
    release, loading = await _slow_load(session, db_factory, seeded)

    started = time.monotonic()
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.take_over_when_aligned(TakeOverWhenAlignedCommand(request_id="", within_deg=3))
    assert refused.value.error_code == "no_leader"  # answered, not queued behind the load
    await session.set_control(None)  # what a hold does to the control
    assert time.monotonic() - started < 2.0
    assert not loading.done()

    release.set()
    await asyncio.wait_for(loading, 10)
    assert session.state().model.model_id == seeded.model_ids[0]


async def test_an_environment_swapped_during_the_load_refuses_the_model(session, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    release, loading = await _slow_load(session, db_factory, seeded)
    await session.unload_environment()
    release.set()
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await asyncio.wait_for(loading, 10)
    assert refused.value.error_code == "environment_changed"
    assert session.state().model is None
