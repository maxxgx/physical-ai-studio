"""One robot in its own process: measure into ``state``, follow ``action``.

The worker does not know what writes ``action``; a leader arm, a policy or a
move to a home position all look the same from here. On connect it seeds
``action`` with the measured position, so with nothing driving it the arm holds
still. An action stamped in the future is approached linearly: each tick moves
the last command ``1/hz / time left`` of the way to the action, so it arrives at
the stamp. Anything stamped within a tick is sent as is. The worker interpolates
because drivers may ignore ``goal_time`` (SO-101 does).

Asked to hold (``hold_key``), the worker latches: from its next tick it sends the measured position as the
target and ignores ``action`` (a late write from a revoked control never moves the arm) until the session releases
it (``release_key``) for a new control. It answers the hold only once the hold is applied, not merely queued:
``HOLD_CONFIRM_SAMPLES`` fresh measurements, each stamped after the hold was sent, within ``near`` of the target and
moving less than ``settle`` from the one before (per joint, from the session). A worker that is frozen or dead, or a
driver whose feedback stops, never answers.

Any exception ends the worker. Nothing retries silently.
"""

from __future__ import annotations

import asyncio
import datetime
import time
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from loguru import logger

from exceptions import RobotDeviceAlreadyOwnedError
from robots.features import feature_names
from runtime_session.bus import Bus, publish_status
from runtime_session.store import ACTION, STATE, FeatureSpec, Store
from schemas.runtime_session import CommandDone, HeldReply, HoldRequest
from workers.base import ProcessWorker
from workers.rate import Rate

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from uuid import UUID

    from physicalai.robot import Robot

DEFAULT_ROBOT_HZ = 100.0


HOLD_CONFIRM_SAMPLES = 3
"""Fresh, settled measurements near the target in a row before a hold counts as applied."""

HOLD_GAP_PERIODS = 2.0
"""A gap between two measurements longer than this many sample periods restarts the confirmation window."""

HOLD_CONFIRM_S = 0.6
"""...and spanning at least this long. A driver may repeat cached states for a short while when its bus drops
replies (OpenArm's SocketCAN transport, for up to 0.5 s, stamped at read time); a streak longer than that cannot be
made of cached states only."""


def hold_key(component: str) -> str:
    """Where a session's robot worker for ``component`` (``environment/follower``) answers a hold."""
    return f"rpc/{component}/hold"


def release_key(component: str) -> str:
    """Where it takes the release of a latched hold, before a new control drives."""
    return f"rpc/{component}/release"


class _Hold:
    """A latched hold, in the child: its target and the window of measurements that may confirm it.

    The window holds consecutive fresh measurements, each stamped after the hold was sent, with no gap longer than
    ``HOLD_GAP_PERIODS`` sample periods. Every one must be within ``near`` of the target, and over the whole window
    no joint may move more than ``settle`` in total (which bounds the velocity too: ``settle`` over
    ``HOLD_CONFIRM_S``). Any gap, stale sample or excess starts the window again from the next measurement.
    """

    def __init__(self, request: HoldRequest, hz: float) -> None:
        self.near = np.asarray(request.near, dtype=np.float64)
        self.settle = np.asarray(request.settle, dtype=np.float64)
        self.max_gap = HOLD_GAP_PERIODS / hz
        self.target: np.ndarray | None = None
        self.sent_at = 0.0
        self.window: list[tuple[float, np.ndarray]] = []
        self.last_stamp: float | None = None
        self.confirmed: HeldReply | None = None
        self.waiting: list[asyncio.Future[HeldReply]] = []

    def _fits(self, positions: np.ndarray) -> bool:
        return (
            bool(np.all(np.isfinite(positions)))
            and len(self.near) == len(positions) == len(self.settle)
            and self.target is not None
            and bool(np.all(np.abs(positions - self.target) <= self.near))
        )

    def observe(self, positions: np.ndarray, stamp: float) -> None:
        """Add a measurement to the window, or start the window again."""
        if self.confirmed is not None or self.target is None:
            return
        if stamp <= self.sent_at or (self.last_stamp is not None and stamp <= self.last_stamp):
            # Not a new measurement since the hold or since the last one: never counted. A driver repeating its
            # last sample (stamped as it was read) eventually opens a gap that restarts the window.
            return
        gap = self.last_stamp is not None and stamp - self.last_stamp > self.max_gap
        self.last_stamp = stamp
        if gap or not self._fits(positions):
            # A gap in feedback, or a measurement away from the target: the window starts again.
            self.window = [(stamp, positions.copy())] if self._fits(positions) else []
            return
        self.window.append((stamp, positions.copy()))
        first = self.window[0][1]
        if not bool(np.all(np.abs(positions - first) <= self.settle)):
            # Moved too far over the window (still moving, or drifting): start again from here.
            self.window = [(stamp, positions.copy())]
            return
        lasted = self.window[-1][0] - self.window[0][0] >= HOLD_CONFIRM_S
        if len(self.window) >= HOLD_CONFIRM_SAMPLES and lasted:
            self.confirmed = HeldReply(held_at=datetime.datetime.now(tz=datetime.UTC))
            for request in self.waiting:
                if not request.done():
                    request.set_result(self.confirmed)
            self.waiting = []


@dataclass(frozen=True, slots=True)
class RobotRecipe:
    """What a child needs to build the robot. Plain data, because it is pickled."""

    robot_id: UUID
    driver: dict[str, Any]
    """The driver as a ``physicalai.config`` dict; rebuilt in the child."""
    joint_names: tuple[str, ...]
    """Store names (``<joint>.pos``), in the driver's order."""
    device_ids: tuple[str, ...]

    @classmethod
    def from_driver(cls, robot_id: UUID, driver: Robot) -> RobotRecipe:
        """Describe a driver that was built but not connected."""
        from physicalai.config import Config

        return cls(
            robot_id=robot_id,
            driver=Config.from_instance(driver).to_dict(),
            joint_names=tuple(feature_names(list(driver.joint_names))),
            device_ids=tuple(driver.device_ids),
        )

    @property
    def spec(self) -> FeatureSpec:
        return FeatureSpec(self.joint_names)


@contextmanager
def claim_robot(recipe: RobotRecipe) -> Iterator[None]:
    """Hold a robot's devices exclusively. See :func:`claim_devices`."""
    # Not the SharedRobot name: a SharedRobot seeing its name locked would try to join us.
    with claim_devices(f"studio-worker-{recipe.robot_id}", recipe.device_ids):
        yield


@contextmanager
def claim_devices(name: str, device_ids: tuple[str, ...]) -> Iterator[None]:
    """Hold devices exclusively, against workers, wizards and ``SharedRobot`` owners.

    Taken by the parent, whose open lock file dies with it, so a child that is
    killed cannot leave the device locked. ``name`` must be unique to the holder.

    Raises:
        RobotDeviceAlreadyOwnedError: Something else holds ``name`` or one of the devices.
    """
    # shortcut: physicalai's lock is private API; replace once physicalai exports a device claim.
    from physicalai.robot.transport._lock import DEVICE_KIND, LockContention, acquire_locks

    try:
        locks = acquire_locks(name, device_ids)
    except LockContention as error:
        raise RobotDeviceAlreadyOwnedError(
            device_ids=(error.identity,) if error.kind == DEVICE_KIND else device_ids or None
        ) from error
    try:
        yield
    finally:
        locks.release_all()


class RobotWorker(ProcessWorker["Robot"]):
    """Drive one robot from the store, or only observe it.

    ``observe_only`` never sends an action, for the robot form's live view.
    Connecting still applies the driver's own setup (an SO-101 follower
    enables torque), as attaching a ``SharedRobot`` did.
    """

    stop_timeout_s = 40.0
    """Disconnecting can park the arm first (the reBot B601 at 30 deg/s), which takes longer than the
    default 10 s; a worker killed partway through leaves the arm powered and its driver not torn down."""

    def __init__(
        self,
        recipe: RobotRecipe,
        store_name: str,
        spec: FeatureSpec,
        *,
        hz: float,
        observe_only: bool = False,
        session_id: str | None = None,
        component: str | None = None,
    ) -> None:
        """Pass ``session_id`` and ``component`` to report a failure on that session's bus."""
        super().__init__(name=f"RobotWorker-{recipe.robot_id}")
        self.recipe = recipe
        self.store_name = store_name
        self.spec = spec
        self.hz = hz
        self.observe_only = observe_only
        self.session_id = session_id
        self.component = component
        self._bus: Bus | None = None
        self._hold: _Hold | None = None
        """The latched hold, in the child; ``None`` while ``action`` is followed."""

    @asynccontextmanager
    async def lifecycle(self) -> AsyncIterator[Robot]:
        from physicalai.config import instantiate

        self._store = Store.attach(self.spec, self.store_name)
        try:
            with Bus.join(self.session_id) if self.session_id else nullcontext() as self._bus:
                driver = cast("Robot", instantiate(self.recipe.driver))
                driver.connect()
                try:
                    self._check_joint_order(driver)
                    if not self.observe_only:
                        observation = driver.get_observation()
                        self._store.write(ACTION, observation.joint_positions, timestamp=observation.timestamp)
                        if self._bus is not None and self.component is not None:
                            self._hold = None
                            self._bus.serve(hold_key(self.component), HoldRequest, self._on_hold)
                            self._bus.serve(release_key(self.component), CommandDone, self._on_release)
                    yield driver
                finally:
                    driver.disconnect()
        finally:
            self._store.close()

    def _check_joint_order(self, driver: Robot) -> None:
        """The store's vectors follow the spec's order; a different robot would get the wrong joints."""
        connected = tuple(feature_names(list(driver.joint_names)))
        if connected != self.spec.joint_names:
            raise RuntimeError(f"Robot reports joints {connected}, the session expects {self.spec.joint_names}")

    async def run_loop(self, context: Robot) -> None:
        try:
            await self._drive(context)
        except Exception as error:
            if self._bus is not None and self.component is not None:
                publish_status(self._bus, self.component, "failed", str(error))
            raise

    async def _on_hold(self, request: HoldRequest) -> HeldReply:
        """Latch (once), and answer once the hold is applied; asking again waits for the same hold."""
        if self._hold is None:
            self._hold = _Hold(request, self.hz)
        if self._hold.confirmed is not None:
            return self._hold.confirmed
        waiting: asyncio.Future[HeldReply] = asyncio.get_running_loop().create_future()
        self._hold.waiting.append(waiting)
        return await waiting

    async def _on_release(self, _request: CommandDone) -> CommandDone:
        """Follow ``action`` again: a new control was granted. Anything still waiting for the hold is refused."""
        hold, self._hold = self._hold, None
        if hold is not None and hold.target is not None:
            # Whatever ``action`` holds now was written while latched (a late writer): start from the held target.
            self._store.write(ACTION, hold.target, timestamp=time.monotonic())
        if hold is not None:
            for request in hold.waiting:
                if not request.done():
                    request.set_exception(RuntimeError("The hold was released before it was confirmed"))
        return CommandDone()

    async def _drive(self, context: Robot) -> None:
        rate = Rate(self.hz, name=self.name)
        tick = 1.0 / self.hz
        command = None  # the last one sent, not measured: measuring would feed tracking lag back in
        while not self.should_stop():
            observation = context.get_observation()
            self._store.write(STATE, observation.joint_positions, timestamp=observation.timestamp)
            if (hold := self._hold) is not None:
                # Latched: the measured position at the hold is the target; ``action`` is ignored.
                if hold.target is None:
                    hold.target = np.asarray(observation.joint_positions, dtype=np.float64).copy()
                    hold.sent_at = time.monotonic()
                    self._store.write(ACTION, hold.target, timestamp=hold.sent_at)
                command = hold.target
                context.send_action(command, goal_time=tick * 3)
                hold.observe(np.asarray(observation.joint_positions, dtype=np.float64), float(observation.timestamp))
                await rate.sleep()
                continue
            action = None if self.observe_only else self._store.read(ACTION)
            if action is not None:
                if command is None:
                    command = observation.joint_positions
                remaining = action.timestamp - time.monotonic()
                command = command + (action.value - command) * (tick / remaining) if remaining > tick else action.value
                context.send_action(command, goal_time=tick * 3)
            await rate.sleep()
        logger.info("Robot worker {} stopped", self.name)
