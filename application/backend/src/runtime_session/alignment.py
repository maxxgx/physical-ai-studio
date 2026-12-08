"""How far the leader arm is from the held follower, joint by joint, and when the leader may take over.

Everything comes from the session's own joint list (``SessionEnvironment.joints``): their names, order, unit and
role. Only arm joints gate a takeover; the gripper is listed but never counted (its unit differs). Readings older
than ``FRESH_S`` are stale: no comparison is trusted, and an armed takeover lapses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from schemas.runtime_session import Alignment, AlignmentJoint, JointUnit, SessionJoint

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

FRESH_S = 0.5
"""A reading at most this old is fresh."""

ENGAGE_AFTER_S = 0.3
"""Every arm joint must stay within the threshold this long, on fresh readings, before the leader takes over."""

_DEGREE_TYPES = ("rebot",)
"""Robot types whose drivers report every joint in degrees (the reBot B601's driver, and its simulation)."""


def joint_units(robot_type: str, joint_names: Sequence[str], driver: object = None) -> list[SessionJoint]:
    """The follower's joints with their unit and role, in its own order.

    The driver's ``joint_units`` (a list in joint order, or a mapping by name) wins; else the robot type's known
    unit; else ``unknown``, which never allows an automatic takeover.
    """
    declared = getattr(driver, "joint_units", None)
    by_name: dict[str, JointUnit] = {}
    if isinstance(declared, dict):
        by_name = {str(name): unit for name, unit in declared.items()}
    elif isinstance(declared, (list, tuple)) and len(declared) == len(joint_names):
        by_name = dict(zip(joint_names, declared, strict=True))
    default: JointUnit = "deg" if any(tag in robot_type.lower() for tag in _DEGREE_TYPES) else "unknown"

    def unit(name: str) -> JointUnit:
        found = by_name.get(name, by_name.get(name.removesuffix(".pos"), default))
        return found if found in _UNITS else "unknown"

    return [
        SessionJoint(name=name, unit=unit(name), role="gripper" if "gripper" in name.lower() else "arm")
        for name in joint_names
    ]


_UNITS = frozenset({"deg", "rad", "m", "normalized", "unknown"})


def compare(
    joints: Sequence[SessionJoint],
    follower: Mapping[str, float] | None,
    follower_age_s: float | None,
    leader: Mapping[str, float] | None,
    leader_age_s: float | None,
    *,
    within_deg: float = 3.0,
) -> Alignment | None:
    """The leader against the follower; ``None`` without a reading from either.

    ``delta`` is follower minus leader, so ``move`` says which way to move the LEADER: ``+`` raises it.
    """
    if follower is None or leader is None or not joints:
        return None
    fresh = (
        follower_age_s is not None
        and leader_age_s is not None
        and follower_age_s <= FRESH_S
        and leader_age_s <= FRESH_S
    )
    names = [joint.name for joint in joints]
    arm = [joint for joint in joints if joint.role == "arm"]
    comparable = (
        set(leader) == set(names)
        and set(follower) >= set(names)
        and bool(arm)
        and all(joint.unit == "deg" for joint in arm)
    )
    units = {joint.unit for joint in arm}
    unit: JointUnit = units.pop() if len(units) == 1 else "unknown"
    rows: list[AlignmentJoint] = []
    for joint in joints:
        if joint.name not in leader or joint.name not in follower:
            continue
        delta = float(follower[joint.name]) - float(leader[joint.name])
        within = abs(delta) <= within_deg
        rows.append(
            AlignmentJoint(
                name=joint.name,
                role=joint.role,
                delta=round(delta, 3),
                move=None if within else ("+" if delta > 0 else "-"),
                within=within,
            )
        )
    rows.sort(key=lambda row: abs(row.delta), reverse=True)
    arm_deltas = [abs(row.delta) for row in rows if row.role == "arm"]
    return Alignment(
        fresh=fresh,
        comparable=comparable,
        unit=unit,
        max_arm=max(arm_deltas) if arm_deltas else None,
        joints=rows,
    )


@dataclass
class TakeoverGate:
    """Decides when an armed takeover engages: every arm joint within ``within_deg`` for ``ENGAGE_AFTER_S`` on
    fresh, comparable readings. Stale or incomparable readings disarm it; leaving the threshold starts the count
    again, so jitter across it never engages."""

    within_deg: float
    _within_since: float | None = None

    def step(self, alignment: Alignment | None, now: float | None = None) -> str:
        """``wait``, ``engage`` or ``disarm`` (with the reason: ``readings_stale``, ``not_comparable``)."""
        now = time.monotonic() if now is None else now
        if alignment is None or not alignment.fresh:
            return "disarm:readings_stale"
        if not alignment.comparable:
            return "disarm:not_comparable"
        if alignment.max_arm is None or alignment.max_arm > self.within_deg:
            self._within_since = None
            return "wait"
        if self._within_since is None:
            self._within_since = now
        return "engage" if now - self._within_since >= ENGAGE_AFTER_S else "wait"
