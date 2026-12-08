"""Leader against follower on the session's own joints (six reBot arm joints and a gripper), and the takeover gate."""

from __future__ import annotations

from runtime_session.alignment import ENGAGE_AFTER_S, TakeoverGate, compare, joint_units

REBOT = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
FOLLOWER = {"shoulder_pan": 10.0, "shoulder_lift": -40.0, "elbow_flex": 60.0, "wrist_flex": 5.0, "wrist_yaw": 0.0,
            "wrist_roll": 90.0, "gripper": -200.0}  # fmt: skip


def _joints(robot_type: str = "ReBot_B601_DM_Follower"):
    return joint_units(robot_type, REBOT)


def test_the_rebot_has_six_arm_joints_in_degrees_and_a_gripper() -> None:
    joints = _joints()
    assert [joint.name for joint in joints] == REBOT
    assert [joint.role for joint in joints] == ["arm"] * 6 + ["gripper"]
    assert {joint.unit for joint in joints} == {"deg"}
    assert {joint.unit for joint in joint_units("SO101_Follower", REBOT)} == {"unknown"}


def test_a_driver_that_declares_its_units_wins() -> None:
    class Driver:
        joint_units = ["deg"] * 6 + ["normalized"]

    joints = joint_units("SO101_Follower", REBOT, Driver())
    assert [joint.unit for joint in joints] == ["deg"] * 6 + ["normalized"]


def test_alignment_lists_seven_joints_and_gates_on_the_six_arm_joints_only() -> None:
    leader = {**FOLLOWER, "shoulder_lift": -26.0, "elbow_flex": 55.0, "gripper": -20.0}  # the gripper is 180 off
    alignment = compare(_joints(), FOLLOWER, 0.05, leader, 0.05)
    assert alignment is not None
    assert len(alignment.joints) == 7
    assert (alignment.fresh, alignment.comparable, alignment.unit) == (True, True, "deg")
    assert alignment.max_arm == 14.0  # the gripper's 180 is listed, not counted
    by_name = {row.name: row for row in alignment.joints}
    assert alignment.joints[0].name == "gripper"  # sorted by |delta|
    assert [row.name for row in alignment.joints[1:3]] == ["shoulder_lift", "elbow_flex"]
    # delta = follower - leader; move says which way to move the LEADER.
    assert (by_name["shoulder_lift"].delta, by_name["shoulder_lift"].move) == (-14.0, "-")
    assert (by_name["elbow_flex"].delta, by_name["elbow_flex"].move) == (5.0, "+")
    assert (by_name["wrist_yaw"].within, by_name["wrist_yaw"].move) == (True, None)


def test_stale_or_missing_readings_are_not_trusted() -> None:
    assert compare(_joints(), FOLLOWER, 0.05, None, None) is None
    stale = compare(_joints(), FOLLOWER, 0.05, FOLLOWER, 0.8)
    assert stale is not None and not stale.fresh
    old_follower = compare(_joints(), FOLLOWER, 0.6, FOLLOWER, 0.05)
    assert old_follower is not None and not old_follower.fresh
    missing = {name: value for name, value in FOLLOWER.items() if name != "wrist_roll"}
    partial = compare(_joints(), FOLLOWER, 0.05, missing, 0.05)
    assert partial is not None and not partial.comparable
    unknown = compare(joint_units("SO101_Follower", REBOT), FOLLOWER, 0.05, FOLLOWER, 0.05)
    assert unknown is not None and not unknown.comparable


def _at(offset: float, *, fresh: bool = True, comparable: bool = True):
    leader = {**FOLLOWER, "shoulder_lift": FOLLOWER["shoulder_lift"] + offset}
    alignment = compare(_joints(), FOLLOWER, 0.05 if fresh else 0.9, leader, 0.05)
    if not comparable:
        alignment = alignment.model_copy(update={"comparable": False})
    return alignment


def test_takeover_engages_only_after_300_ms_within_three_degrees() -> None:
    gate = TakeoverGate(within_deg=3.0)
    assert gate.step(_at(14), now=0.0) == "wait"
    assert gate.step(_at(2.5), now=1.0) == "wait"
    assert gate.step(_at(2.0), now=1.0 + ENGAGE_AFTER_S / 2) == "wait"
    assert gate.step(_at(1.0), now=1.0 + ENGAGE_AFTER_S) == "engage"


def test_jitter_across_the_threshold_never_engages() -> None:
    gate = TakeoverGate(within_deg=3.0)
    now = 0.0
    for step in range(40):
        offset = 2.9 if step % 2 == 0 else 3.1  # in, out, in, out every 100 ms
        assert gate.step(_at(offset), now=now) == "wait"
        now += 0.1


def test_stale_or_incomparable_readings_disarm() -> None:
    gate = TakeoverGate(within_deg=3.0)
    assert gate.step(_at(1.0), now=0.0) == "wait"
    assert gate.step(_at(1.0, fresh=False), now=0.2) == "disarm:readings_stale"
    assert TakeoverGate(3.0).step(_at(1.0, comparable=False), now=0.0) == "disarm:not_comparable"
    assert TakeoverGate(3.0).step(None, now=0.0) == "disarm:readings_stale"


def test_a_non_finite_reading_never_passes_the_gate() -> None:
    """Review #12: one arm joint NaN and another 20 degrees off must never engage."""
    leader = {**FOLLOWER, "shoulder_pan": float("nan"), "elbow_flex": FOLLOWER["elbow_flex"] + 20.0}
    alignment = compare(_joints(), FOLLOWER, 0.05, leader, 0.05)
    assert alignment is not None
    assert not alignment.comparable
    assert "shoulder_pan" not in {row.name for row in alignment.joints}  # never shown as a number
    gate = TakeoverGate(within_deg=3.0)
    assert gate.step(alignment, now=0.0) == "disarm:not_comparable"
    infinite = {**FOLLOWER, "wrist_roll": float("inf")}
    assert not compare(_joints(), infinite, 0.05, FOLLOWER, 0.05).comparable


def test_every_arm_joint_is_checked_unrounded_and_the_threshold_is_capped() -> None:
    gate = TakeoverGate(within_deg=10.0)
    assert gate.within_deg == 3.0  # the server caps an automatic takeover at 3 degrees
    just_over = _at(3.0004)  # shown as 3.0 once rounded, still outside
    assert just_over.max_arm > 3.0
    assert gate.step(just_over, now=0.0) == "wait"
    assert gate.step(just_over, now=1.0) == "wait"
    # Only the gripper is excluded: it may be far off and the arm still engages.
    leader = {**FOLLOWER, "gripper": FOLLOWER["gripper"] + 90.0}
    near = compare(_joints(), FOLLOWER, 0.05, leader, 0.05)
    assert gate.step(near, now=2.0) == "wait"
    assert gate.step(near, now=2.0 + ENGAGE_AFTER_S + 0.01) == "engage"


def test_the_command_refuses_a_threshold_over_three_degrees() -> None:
    import pytest
    from pydantic import ValidationError

    from schemas.runtime_session import TakeOverWhenAlignedCommand

    with pytest.raises(ValidationError):
        TakeOverWhenAlignedCommand(request_id="", within_deg=30)
    assert TakeOverWhenAlignedCommand(request_id="", within_deg=3).within_deg == 3


OPENARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll"]


def test_openarm_reports_seven_arm_joints_and_a_gripper_in_degrees() -> None:
    """Review #13: OpenArm's driver reports degrees (verified in its source); its gripper never gates."""
    names = [f"{name}.pos" for name in [*OPENARM, "gripper"]]
    for robot_type in ("OpenArm_Follower", "OpenArm_Leader"):
        joints = joint_units(robot_type, names)
        assert [(joint.unit, joint.role) for joint in joints] == [("deg", "arm")] * 7 + [("deg", "gripper")]
    bimanual = [f"{side}_{name}.pos" for side in ("left", "right") for name in [*OPENARM, "gripper"]]
    joints = joint_units("BimanualOpenArm_Follower", bimanual)
    assert [joint.name for joint in joints if joint.role == "gripper"] == ["left_gripper.pos", "right_gripper.pos"]
    assert {joint.unit for joint in joints} == {"deg"}
    assert len([joint for joint in joints if joint.role == "arm"]) == 14
    # Leader and follower of one OpenArm compare: the takeover card works.
    follower = dict.fromkeys(names, 10.0)
    assert compare(joint_units("OpenArm_Follower", names), follower, 0.05, follower, 0.05).comparable
    # An unverified type stays unknown: never guessed.
    assert {joint.unit for joint in joint_units("SomeArm_Follower", names)} == {"unknown"}


def test_the_dwell_needs_distinct_advancing_samples() -> None:
    """Review r2 #5: polling one unchanged sample for 301 ms engaged."""
    gate = TakeoverGate(within_deg=3.0)
    aligned = _at(1.0)
    for step in range(40):  # the same follower and leader samples, read again and again
        assert gate.step(aligned, now=step * 0.01, stamps=(5.0, 5.0)) == "wait"
    fresh = TakeoverGate(within_deg=3.0)
    decisions = [fresh.step(aligned, now=t * 0.05, stamps=(10 + t * 0.05, 10 + t * 0.05)) for t in range(10)]
    assert decisions[-1] == "engage"
