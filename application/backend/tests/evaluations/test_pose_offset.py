"""The start-pose offset and the acknowledged runtime, stored on each trial at Start."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from schemas.evaluation import Scene, SceneStart
from schemas.runtime_session import SessionJoint
from services.evaluation_runner import pose_offset
from services.evaluation_service import EvaluationService
from tests.runtime_session.fixtures import make_environment

from .test_runner import _evaluation, _go, _read, _until

JOINTS = [
    SessionJoint(name="shoulder_pan", unit="deg", role="arm"),
    SessionJoint(name="shoulder_lift", unit="deg", role="arm"),
    SessionJoint(name="gripper", unit="deg", role="gripper"),
]


def _scene(joints: dict[str, float] | None) -> Scene:
    return Scene(id="S1", name="Near", prompt="p", start=SceneStart(joints=joints) if joints is not None else None)


def test_the_offset_is_follower_minus_pose_over_arm_joints_only() -> None:
    offset = pose_offset(
        _scene({"shoulder_pan": 10.0, "shoulder_lift": -40.0, "gripper": -200.0}),
        JOINTS,
        {"shoulder_pan": 12.0, "shoulder_lift": -46.0, "gripper": -20.0},
        0.05,
    )
    assert offset is not None
    assert offset.joints == {"shoulder_pan": 2.0, "shoulder_lift": -6.0}  # no gripper
    assert (offset.max, offset.worst, offset.unit) == (6.0, "shoulder_lift", "deg")


@pytest.mark.parametrize(
    ("scene", "reading", "age"),
    [
        (_scene(None), {"shoulder_pan": 1.0, "shoulder_lift": 1.0}, 0.05),  # no start pose: not measured
        (_scene({}), {"shoulder_pan": 1.0, "shoulder_lift": 1.0}, 0.05),
        (_scene({"shoulder_pan": 1.0}), None, None),  # no reading
        (_scene({"shoulder_pan": 1.0}), {"shoulder_pan": 1.0, "shoulder_lift": 1.0}, 0.9),  # stale reading
        (_scene({"wrist_roll": 1.0}), {"shoulder_pan": 1.0, "shoulder_lift": 1.0}, 0.05),  # no joint in common
    ],
)
def test_no_pose_or_no_fresh_reading_is_not_measured(scene, reading, age) -> None:
    assert pose_offset(scene, JOINTS, reading, age) is None


async def test_start_stores_the_offset_and_the_acknowledged_runtime(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _until(lambda: session.follower_reading()[0] is not None)
    reading, _ = session.follower_reading()
    pose = {name: value - 1.5 for name, value in reading.items()}
    scenes = [s.model_copy(update={"start": SceneStart(joints=pose)}) for s in evaluation.scenes]
    async with db_factory() as db:
        await EvaluationService(db).set_evaluation_scenes(seeded.project_id, evaluation.id, scenes)

    started = await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    arm = [joint.name for joint in session.state().environment.joints if joint.role == "arm"]
    assert started.start_pose_offset is not None
    assert set(started.start_pose_offset.joints) == set(arm)
    assert started.start_pose_offset.max == pytest.approx(1.5, abs=0.2)
    assert started.runtime.model_dump() == {
        "backend": "torch",
        "variant": "original",
        "device_requested": "cpu",
        "device_resolved": None,  # the worker said nothing: never invented
    }
    stored = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert stored.start_pose_offset == started.start_pose_offset


async def test_a_scene_without_a_pose_is_not_measured(session, runner, db_factory, seeded) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    started = await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    assert started.start_pose_offset is None


def test_resolved_device_comes_from_the_session_model_only() -> None:
    from services.evaluation_runner import trial_runtime

    model = SimpleNamespace(backend="openvino", variant="int8", device="auto", resolved_device="GPU.0")
    assert trial_runtime(model).device_resolved == "GPU.0"
    assert trial_runtime(SimpleNamespace(**{**vars(model), "resolved_device": None})).device_resolved is None
