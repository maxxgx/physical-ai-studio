"""One robot in its own process: measure into ``state``, follow ``action``.

The worker does not know what writes ``action``; a leader arm, a policy or a
move to a home position all look the same from here. On connect it seeds
``action`` with the measured position, so with nothing driving it the arm holds
still. An action stamped in the future is approached linearly: each tick moves
the last command ``1/hz / time left`` of the way to the action, so it arrives at
the stamp. Anything stamped within a tick is sent as is. The worker interpolates
because drivers may ignore ``goal_time`` (SO-101 does).

Any exception ends the worker. Nothing retries silently.
"""

from __future__ import annotations

import inspect
import time
from contextlib import ExitStack, asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from loguru import logger
from pydantic import BaseModel

from exceptions import RobotDeviceAlreadyOwnedError
from robots.features import feature_names
from runtime_session.bus import Bus, publish_status
from runtime_session.store import ACTION, STATE, FeatureSpec, Store
from workers.base import ProcessWorker
from workers.rate import Rate

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from uuid import UUID

    from physicalai.robot import Robot

DEFAULT_ROBOT_HZ = 100.0

RELEASE = "rpc/robot/release"
"""Served by a session's follower worker: release arms for posing by hand, or hold them again."""


class ReleaseRequest(BaseModel):
    released: bool
    side: str | None = None


class ReleaseReply(BaseModel):
    released: list[str]
    """The sides released now (``all`` for a one-armed follower)."""


class ReleaseRefusedError(RuntimeError):
    """The driver cannot release, or refused to hold again (the arm still moves): nothing changed."""

    error_code = "release_refused"


class ReleaseUncertainError(RuntimeError):
    """Releasing or holding failed partway: which arms are released is not known."""

    error_code = "release_uncertain"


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
        self._released: tuple[str, ...] = ()
        """Released sides: no action is sent while any is, and the next one starts from the measured position."""
        self._command: Any = None
        """The last command sent, not measured: measuring would feed tracking lag back in."""
        self._sent_before_release: np.ndarray | None = None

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
                    with ExitStack() as served:
                        if not self.observe_only:
                            observation = driver.get_observation()
                            self._store.write(ACTION, observation.joint_positions, timestamp=observation.timestamp)
                            if self._bus is not None:
                                # On this process's loop: a request runs between two ticks, never during one.
                                handler = self._release_handler(driver)
                                served.enter_context(self._bus.serve(RELEASE, ReleaseRequest, handler))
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

    async def _drive(self, context: Robot) -> None:
        rate = Rate(self.hz, name=self.name)
        tick = 1.0 / self.hz
        while not self.should_stop():
            observation = context.get_observation()
            self._store.write(STATE, observation.joint_positions, timestamp=observation.timestamp)
            # A released arm is posed by hand: nothing is sent until it is held again.
            action = None if self.observe_only or self._released else self._store.read(ACTION)
            if action is not None:
                command = self._command if self._command is not None else observation.joint_positions
                remaining = action.timestamp - time.monotonic()
                command = command + (action.value - command) * (tick / remaining) if remaining > tick else action.value
                context.send_action(command, goal_time=tick * 3)
                self._command = command
            await rate.sleep()
        logger.info("Robot worker {} stopped", self.name)

    def _release_handler(self, driver: Robot) -> Any:
        """Serve :data:`RELEASE` for a driver with ``set_released`` (the OpenArm follower's manual release)."""
        set_released = getattr(driver, "set_released", None)
        sided = callable(set_released) and "side" in inspect.signature(set_released).parameters

        def released_now() -> tuple[str, ...]:
            released = getattr(driver, "released", ())
            return tuple(released) if not isinstance(released, bool) else (("all",) if released else ())

        def release(request: ReleaseRequest) -> ReleaseReply:
            if not callable(set_released):
                raise ReleaseRefusedError("This follower cannot be released for posing by hand")
            if request.side is not None and not sided:
                raise ReleaseRefusedError("This follower has no separate arms to release")
            side = request.side if sided else None
            before = released_now()
            if not request.released and not before:
                return ReleaseReply(released=[])  # held already: nothing to do, the command stays as it is
            if request.released and not before:
                # What the arms were last sent, before anything is released: what they hold again from.
                self._sent_before_release = None if self._command is None else np.array(self._command, copy=True)
            self._released = ("all",)  # nothing is sent while this runs
            reseeded: np.ndarray | None = None
            try:
                if sided:
                    set_released(released=request.released, side=side)
                else:
                    set_released(released=request.released)
                if not request.released:
                    reseeded = self._reseeded(driver, side)
            except ValueError as error:  # the arm still moves, or reads nothing valid: it stays released
                self._released = released_now()
                raise ReleaseRefusedError(str(error)) from error
            except Exception as error:
                self._released = released_now() or ("all",)
                raise ReleaseUncertainError(f"{error}: treat the arms as released") from error
            if reseeded is not None:
                self._store.write(ACTION, reseeded, timestamp=time.monotonic())
                self._command = reseeded
            self._released = released_now()
            logger.info("Robot worker {}: released {}", self.name, list(self._released) or "none")
            return ReleaseReply(released=list(self._released))

        return release

    def _reseeded(self, driver: Robot, side: str | None) -> np.ndarray:
        """The command to send once ``side`` is held again: its joints, gripper included, where they are now.

        A release frees the gripper too (OpenArm plugin 8e17e78), so it is held where it was left by hand. The
        other arm's joints keep what was last sent before the release, so whatever ``action`` held meanwhile (a
        HOLD written while the arm was moved by hand, say) does not pull an arm back or retarget the other arm.
        """
        measured = np.asarray(driver.get_observation().joint_positions, dtype=np.float64)
        if not np.isfinite(measured).all():
            raise ValueError("The follower reports no valid position")
        sent = self._sent_before_release
        if sent is None:
            last = self._store.read(ACTION)
            sent = np.array(last.value if last is not None else measured, dtype=np.float64, copy=True)
        held = np.array(sent, dtype=np.float64, copy=True)
        for index, name in enumerate(self.spec.joint_names):
            if side is None or name.startswith(f"{side}_"):
                held[index] = measured[index]
        return held
