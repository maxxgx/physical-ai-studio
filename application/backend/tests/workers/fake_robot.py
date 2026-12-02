"""A config-exportable robot driver for the robot worker tests.

It is rebuilt from its config in a spawned child, so it reports through files:
every ``send_action`` appends a JSON line to ``log``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from physicalai.config import export_config


@dataclass
class FakeObservation:
    joint_positions: np.ndarray
    timestamp: float


@export_config
class FakeRobot:
    def __init__(self, log: str, joints: list[str], start: list[float], fail_connect: bool = False) -> None:
        self.log = log
        self._joints = joints
        self._position = np.asarray(start, dtype=np.float64)
        self._fail_connect = fail_connect
        self._connected = False
        self._last: FakeObservation | None = None

    @property
    def joint_names(self) -> list[str]:
        return self._joints

    @property
    def device_ids(self) -> tuple[str, ...]:
        return (f"fake:{self.log}",)

    def connect(self) -> None:
        if self._fail_connect:
            raise ConnectionError("Failed to open serial port /dev/fake")
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_observation(self) -> FakeObservation:
        # A test freezes the robot, as a SharedRobot whose owner is gone returns its last state, by
        # touching ``<log>.freeze``.
        if self._last is not None and Path(f"{self.log}.freeze").exists():
            return self._last
        self._last = FakeObservation(self._position.copy(), time.monotonic())
        return self._last

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        self._position = np.asarray(action, dtype=np.float64)
        with Path(self.log).open("a") as log:
            log.write(json.dumps({"action": self._position.tolist(), "goal_time": goal_time}) + "\n")


def sent_actions(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


class FakeTorqueRobot(FakeRobot):
    """A :class:`FakeRobot` that can switch its torque, as ``TorqueControllable`` leaders do; free at first."""

    torque = False

    def set_torque(self, *, enabled: bool) -> None:
        self.torque = enabled

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        if not self.torque:
            raise RuntimeError("Cannot send actions with torque off")
        super().send_action(action, goal_time=goal_time)


class FakeReleasableRobot(FakeRobot):
    """A :class:`FakeRobot` with an OpenArm-like manual release (``set_released``), one-armed.

    While released it reads its position from ``<log>.pose`` (a JSON list), as if posed by hand, and
    ``send_action`` raises. Touching ``<log>.moving`` makes holding it again fail, as an arm still moving;
    ``<log>.broken`` makes any change fail partway, leaving it released.
    """

    released = False

    def set_released(self, *, released: bool) -> None:
        if Path(f"{self.log}.broken").exists():  # failed partway, as a motion loop that never confirms
            self.released = True
            raise RuntimeError("The motion loop did not confirm the release")
        if not released and Path(f"{self.log}.moving").exists():
            raise ValueError("The arm still moves (40 deg/s): hold it still, then hold it again")
        self.released = released

    def get_observation(self) -> FakeObservation:
        pose = Path(f"{self.log}.pose")
        if self.released and pose.exists():
            self._position = np.asarray(json.loads(pose.read_text()), dtype=np.float64)
        return super().get_observation()

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        if self.released:
            raise RuntimeError("released: hold it again before sending actions")
        super().send_action(action, goal_time=goal_time)
