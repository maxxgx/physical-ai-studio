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
it (``release_key``) for a new control, after which the next command starts from the measured position. It
answers a hold only on a current window of feedback (see ``_Hold``): fresh measurements stamped after the hold and
after the request, without gaps, near the target and with a small per-joint excursion over the window. It keeps
evaluating feedback for as long as it is latched, so a later request never gets an earlier answer. Each answer names
the robot and the latch. A worker that is frozen or dead, or a driver whose feedback stops, never answers.

Any exception ends the worker. Nothing retries silently.
"""

from __future__ import annotations

import asyncio
import datetime
import time
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import numpy as np
from loguru import logger

from exceptions import RobotDeviceAlreadyOwnedError, RuntimeSessionCommandError
from robots.features import feature_names
from runtime_session.bus import Bus, publish_status
from runtime_session.store import ACTION, STATE, FeatureSpec, Store
from schemas.runtime_session import CommandDone, HoldReceipt, HoldRequest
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
    """A latched hold, in the child: its target, and the rolling window of measurements that may confirm it.

    Feedback is evaluated for as long as the hold is latched, not just until a first confirmation. The window holds
    consecutive fresh measurements, each stamped after the hold was sent, with no gap longer than
    ``HOLD_GAP_PERIODS`` sample periods, and slides to the last ``HOLD_CONFIRM_S``. Every measurement must be within
    ``near`` of the target, and each joint's excursion over the window (its max - min) within ``settle``. Any gap,
    stale sample or excess starts the window again. A request is answered only by a qualifying window made entirely
    of measurements taken after the request arrived: an old confirmation is never handed out again.
    """

    def __init__(self, request: HoldRequest, hz: float, latch: int = 0) -> None:
        self.near = np.asarray(request.near, dtype=np.float64)
        self.settle = np.asarray(request.settle, dtype=np.float64)
        self.max_gap = HOLD_GAP_PERIODS / hz
        self.latch = latch
        """Which latch of this worker it is (one per hold, from 1)."""
        self.target: np.ndarray | None = None
        self.sent_at = 0.0
        self.window: list[tuple[float, np.ndarray]] = []
        self.last_stamp: float | None = None
        self.qualifies = False
        """Whether the window ending at the latest measurement proves the hold right now."""
        self.waiting: list[tuple[float, asyncio.Future[datetime.datetime]]] = []

    def ask(self, at: float) -> asyncio.Future[datetime.datetime]:
        """When the hold is proven by a full window of measurements all stamped after ``at`` (monotonic): history
        from before the request never counts towards its answer."""
        future: asyncio.Future[datetime.datetime] = asyncio.get_running_loop().create_future()
        self.waiting.append((at, future))
        return future

    def _fits(self, positions: np.ndarray) -> bool:
        return (
            bool(np.all(np.isfinite(positions)))
            and len(self.near) == len(positions) == len(self.settle)
            and self.target is not None
            and bool(np.all(np.abs(positions - self.target) <= self.near))
        )

    def observe(self, positions: np.ndarray, stamp: float) -> None:
        """Add a measurement to the window, or start the window again; answer what it proves."""
        if self.target is None:
            return
        if stamp <= self.sent_at or (self.last_stamp is not None and stamp <= self.last_stamp):
            # Not a new measurement since the hold or since the last one: never counted. A driver repeating its
            # last sample (stamped as it was read) eventually opens a gap that restarts the window.
            return
        gap = self.last_stamp is not None and stamp - self.last_stamp > self.max_gap
        self.last_stamp = stamp
        self.qualifies = False
        if gap or not self._fits(positions):
            # A gap in feedback, or a measurement away from the target: the window starts again.
            self.window = [(stamp, positions.copy())] if self._fits(positions) else []
            return
        self.window.append((stamp, positions.copy()))
        while len(self.window) > HOLD_CONFIRM_SAMPLES and self.window[-1][0] - self.window[1][0] >= HOLD_CONFIRM_S:
            self.window.pop(0)  # slides: the window still spans HOLD_CONFIRM_S without it
        values = np.stack([sample for _, sample in self.window])
        if not bool(np.all(values.max(axis=0) - values.min(axis=0) <= self.settle)):
            # Moved too far within the window (still moving, drifting or oscillating): start again from here.
            self.window = [(stamp, positions.copy())]
            return
        lasted = self.window[-1][0] - self.window[0][0] >= HOLD_CONFIRM_S
        self.qualifies = len(self.window) >= HOLD_CONFIRM_SAMPLES and lasted
        if self.qualifies:
            now = datetime.datetime.now(tz=datetime.UTC)
            still: list[tuple[float, asyncio.Future[datetime.datetime]]] = []
            for at, future in self.waiting:
                if future.done():
                    continue
                if at < self.window[0][0]:
                    future.set_result(now)
                else:
                    still.append((at, future))
            self.waiting = still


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
        self.instance_id = uuid4().hex
        """This worker, not another one for the same robot (a reconnect makes a new one): hold receipts name it."""
        self.store_name = store_name
        self.spec = spec
        self.hz = hz
        self.observe_only = observe_only
        self.session_id = session_id
        self.component = component
        self._bus: Bus | None = None
        self._hold: _Hold | None = None
        """The latched hold, in the child; ``None`` while ``action`` is followed."""
        self._latches = 0
        self._released = 0
        """Releases this worker took: the receipt says which release generation its latch belongs to."""
        self._resync = False
        """Set by a release: the next command starts from the measured position, not the last one sent."""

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

    async def _on_hold(self, request: HoldRequest) -> HoldReceipt:
        """Latch (once), and answer once a current window proves the hold applied; never an earlier answer.

        Raises:
            RuntimeSessionCommandError: ``follower_changed``: this worker drives another robot than the one named.
        """
        robot_id = str(self.recipe.robot_id)
        if (request.robot_id is not None and request.robot_id != robot_id) or (
            request.instance is not None and request.instance != self.instance_id
        ):
            raise RuntimeSessionCommandError(
                "Another follower is connected than the one asked to hold.", error_code="follower_changed"
            )
        if self._hold is None:
            self._latches += 1
            self._hold = _Hold(request, self.hz, latch=self._latches)
        hold = self._hold
        held_at = await hold.ask(time.monotonic())
        return HoldReceipt(
            held_at=held_at, robot_id=robot_id, latch=hold.latch, instance=self.instance_id, releases=self._released
        )

    async def _on_release(self, _request: CommandDone) -> CommandDone:
        """Follow ``action`` again: a new control was granted. Anything still waiting for the hold is refused."""
        hold, self._hold = self._hold, None
        self._released += 1
        self._resync = True
        if hold is not None and hold.target is not None:
            # Whatever ``action`` holds now was written while latched (a late writer): start from the held target.
            self._store.write(ACTION, hold.target, timestamp=time.monotonic())
        if hold is not None:
            for _at, request in hold.waiting:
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
                if command is None or self._resync:
                    # After a hold, a new control eases in from where the arm measures now.
                    command = observation.joint_positions
                    self._resync = False
                remaining = action.timestamp - time.monotonic()
                command = command + (action.value - command) * (tick / remaining) if remaining > tick else action.value
                context.send_action(command, goal_time=tick * 3)
            await rate.sleep()
        logger.info("Robot worker {} stopped", self.name)
