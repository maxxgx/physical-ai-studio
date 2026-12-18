"""Read the leader arm while nothing else uses it, so the run page can match it to the held follower.

Teleoperation borrows the leader driver; the monitor stops before teleop starts and starts again once the follower
holds, so two threads never read one driver at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING, Any

from loguru import logger

from robots.features import feature_names
from runtime_session.controls.teleop import pass_follower

if TYPE_CHECKING:
    from collections.abc import Callable

    from physicalai.robot import Robot

    from runtime_session.store import Store

MONITOR_HZ = 20.0

STOP_WAIT_S = 2.0
"""How long ``stop`` waits for a read in flight."""


class LeaderMonitor:
    """The leader's latest joint positions, by feature name (``shoulder_pan.pos``), and when they were read."""

    def __init__(self, hz: float = MONITOR_HZ) -> None:
        self._period = 1.0 / hz
        self._task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        self._leader: Robot | None = None
        self._latest: dict[str, float] | None = None
        self._read_at: float | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def read_at(self) -> float | None:
        """When the latest reading was taken (monotonic, the driver's own stamp)."""
        return self._read_at

    def reading(self) -> tuple[dict[str, float] | None, float | None]:
        """The latest reading and its age in seconds; ``(None, None)`` before the first."""
        if self._latest is None or self._read_at is None:
            return None, None
        return dict(self._latest), time.monotonic() - self._read_at

    def start(self, leader: Robot, store: Callable[[], Store | None] | None = None) -> None:
        """Read ``leader`` until stopped; a no-op if it already reads this one.

        ``store`` gives the session's store, whose follower joints a leader that solves from them (the VR headset
        leader) gets before each reading, as teleoperation gives them.
        """
        if self.running and self._leader is leader:
            return
        if self.running:
            raise RuntimeError("Stop the monitor before it reads another leader")
        self._leader = leader
        self._stopping = asyncio.Event()
        self._task = asyncio.create_task(self._run(leader, self._stopping, store), name="leader-monitor")

    async def stop(self) -> None:
        """Stop reading, waiting for a read in flight: the driver is then free for teleoperation."""
        task, self._task = self._task, None
        self._stopping.set()
        if task is not None:
            # Not cancelled: a read in flight runs in a thread, which cancelling would not wait for. A driver that
            # never answers is given up on after STOP_WAIT_S, so a hung leader never hangs the session with it.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(task), STOP_WAIT_S)
        self._leader = None

    async def _run(
        self, leader: Robot, stopping: asyncio.Event, store: Callable[[], Store | None] | None = None
    ) -> None:
        names = feature_names(list(leader.joint_names))  # as the follower's joints are named in the store
        failures = 0
        while not stopping.is_set():
            try:
                observation = await asyncio.to_thread(_read, leader, store)
                self._latest = {
                    name: float(value) for name, value in zip(names, observation.joint_positions, strict=False)
                }
                # The driver's capture time (monotonic): a driver that repeats its last state ages it.
                stamp = getattr(observation, "timestamp", None)
                self._read_at = float(stamp) if isinstance(stamp, (int, float)) else time.monotonic()
                failures = 0
            except Exception as error:
                failures += 1
                if failures == 1:
                    logger.warning("Reading the leader arm failed: {}", error)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stopping.wait(), self._period)


def _read(leader: Robot, store: Callable[[], Store | None] | None) -> Any:
    """One reading, after the follower's joints reach a leader that needs them (on the same thread)."""
    if store is not None:
        pass_follower(leader, store())
    return leader.get_observation()
