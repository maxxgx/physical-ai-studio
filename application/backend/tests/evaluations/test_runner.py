"""Trials in a live runtime session: the model drives while the dataset records, then the follower is handed back.

Fake devices, a fake model worker (an oracle, no real model is loaded) and a fake dataset worker that logs what
it records.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx
import pytest

from exceptions import EvaluationError, ResourceNotFoundError
from runtime_session.bus import command_key
from runtime_session.session import Resolvers, RuntimeSession
from schemas.dataset import Dataset
from schemas.evaluation import (
    EvaluationCreate,
    EvaluationModel,
    Scene,
    SceneReset,
    SceneSetWrite,
    SceneStart,
    SimObjectPose,
    TrialOutcome,
)
from schemas.runtime_session import DiscardEpisodeCommand, ModelControlConfig, StartEpisodeCommand, TeleopControlConfig
from services.dataset_service import DatasetService
from services.evaluation_runner import EvaluationRunner
from services.evaluation_service import EvaluationService
from services.model_service import ModelService
from services.scene_reset import capture_start, follower_joints, move_time
from tests.runtime_session.fixtures import make_environment
from tests.workers.fake_dataset import FakeDatasetWorker, recording_log
from tests.workers.fake_model import FakeModelWorker
from workers.dataset_worker import RecordingStatus

if TYPE_CHECKING:
    from schemas.evaluation import Evaluation

    from .conftest import Seeded

PROMPT = "Put the battery in the blue box"


@pytest.fixture
def fake_workers():
    with (
        patch("runtime_session.model.ModelWorker", FakeModelWorker),
        patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker),
    ):
        yield


async def _unresolvable(_what: object) -> None:
    raise AssertionError("the runner loads datasets and models by id only")


@pytest.fixture
async def session(new_session, fake_cameras, fake_workers, db_factory, seeded: Seeded) -> RuntimeSession:
    """A session in the seeded project that looks datasets and models up in the test database, as the socket's does."""

    async def dataset(dataset_id):
        async with db_factory() as db:
            return await DatasetService(db).get_dataset_by_id(dataset_id)

    async def model(model_id):
        async with db_factory() as db:
            return await ModelService(db).get_model_by_id(model_id)

    opened = await new_session(Resolvers(environment=_unresolvable, dataset=dataset, model=model))
    opened.project_id = seeded.project_id
    return opened


@pytest.fixture
def runner(registry, db_factory) -> EvaluationRunner:
    return EvaluationRunner(registry, db=db_factory)


async def _evaluation(db_factory, seeded: Seeded, **settings) -> Evaluation:
    async with db_factory() as db:
        service = EvaluationService(db)
        scene_set = await service.create_scene_set(
            seeded.project_id, SceneSetWrite(name="Spots", scenes=[Scene(id="S1", name="Near", prompt=PROMPT)])
        )
        create = EvaluationCreate(
            name="Friday",
            scene_set_id=scene_set.id,
            models=[EvaluationModel(model_id=model_id, backend="torch", device="cpu") for model_id in seeded.model_ids],
            dataset_id=seeded.dataset_id,
            control={"hz": 50, "grace_s": 0},
            **{"time_limit_s": None, **settings},
        )
        return await service.create_evaluation(seeded.project_id, create, ModelService(db), DatasetService(db))


async def _until(condition, within: float = 10.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        assert time.monotonic() < deadline, "condition never held"
        await asyncio.sleep(0.02)


def _log(seeded: Seeded) -> list[dict]:
    return recording_log(Path(_dataset(seeded).path) / "recording.jsonl")


def _dataset(seeded: Seeded) -> Dataset:
    return Dataset(
        id=seeded.dataset_id,
        name="Evals",
        default_task="",
        project_id=seeded.project_id,
        environment_id=seeded.environment_id,
    )


async def _read(db_factory, seeded: Seeded, evaluation: Evaluation) -> Evaluation:
    async with db_factory() as db:
        return await EvaluationService(db).get_evaluation(seeded.project_id, evaluation.id)


async def test_each_trial_runs_its_model_records_one_episode_with_the_prompt_and_hands_back(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    f, h = seeded.model_ids

    started = await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)
    assert (started.status, started.model_id) == ("running", f)
    assert started.started_at is not None
    state = session.state()
    assert (state.model.model_id, state.model.backend) == (f, "torch")
    assert state.control == ModelControlConfig(task=PROMPT, hz=50, grace_s=0)
    assert state.dataset.dataset_id == seeded.dataset_id
    await _until(lambda: session.state().dataset.is_recording)
    assert runner.running_trial(evaluation.id) == 0
    live = await _read(db_factory, seeded, evaluation)
    assert (live.status, live.current_trial, live.next_trial) == ("running", 0, 1)
    # The model drives: the oracle climbs.
    start = session.store.read("state").value[0]
    await _until(lambda: session.store.read("state").value[0] > start + 3)

    scored = await runner.score_trial(
        seeded.project_id, evaluation.id, 0, TrialOutcome(outcome="success", grasp_attempts=1, time_to_release_s=4.5)
    )
    assert (scored.status, scored.outcome, scored.grasp_attempts) == ("scored", "success", 1)
    assert scored.time_to_release_s == 4.5
    assert (scored.episode_index, scored.ended_by, scored.error) == (0, "operator", None)
    assert session.state().control == TeleopControlConfig()
    await _until(lambda: not session.state().dataset.is_recording)
    assert session.state().dataset.episodes_recorded == 1
    assert runner.running_trial(evaluation.id) is None

    # The next trial swaps the model, records the next episode, and is stopped first, then scored.
    await runner.start_trial(seeded.project_id, evaluation.id, 1, session.id)
    assert session.state().model.model_id == h
    await asyncio.sleep(0.3)
    stopped = await runner.stop_trial(seeded.project_id, evaluation.id, 1)
    assert (stopped.status, stopped.episode_index, stopped.outcome) == ("stopped", 1, None)
    assert session.state().control == TeleopControlConfig()
    await runner.score_trial(seeded.project_id, evaluation.id, 1, TrialOutcome(outcome="wrong box", human_touch=True))

    events = _log(seeded)
    assert [event["task"] for event in events if event["event"] == "first_frame"] == [PROMPT, PROMPT]
    assert [event["event"] for event in events if event["event"] in {"save", "discard"}] == ["save", "save"]

    done = await _read(db_factory, seeded, evaluation)
    assert (done.status, done.n_scored) == ("finished", 2)
    assert done.started_at is not None and done.finished_at is not None
    assert done.trials[1].human_touch
    async with db_factory() as db:
        results = await EvaluationService(db).results(seeded.project_id, evaluation.id)
    assert [(m.name, m.n, m.successes) for m in results.models] == [("F", 1, 1), ("H", 1, 0)]


async def test_the_time_limit_saves_the_episode_and_hands_back(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment(leader=False))  # no leader: the follower holds afterwards
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=1.0)
    await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)
    assert isinstance(session.state().control, ModelControlConfig)

    await _until(lambda: runner.running_trial(evaluation.id) is None, within=15)
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.status, trial.ended_by, trial.episode_index) == ("stopped", "time_limit", 0)
    assert session.state().control is None
    assert (trial.ended_at - trial.started_at).total_seconds() >= 1.0
    # The operator scores it afterwards.
    scored = await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialOutcome(outcome="timeout"))
    assert scored.outcome == "timeout"


async def test_reset_discards_the_running_episode_and_the_trial_can_run_again(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)
    await asyncio.sleep(0.2)
    reset = await runner.reset_trial(seeded.project_id, evaluation.id, 0)
    assert (reset.status, reset.started_at) == ("pending", None)
    assert session.state().control == TeleopControlConfig()
    await _until(lambda: not session.state().dataset.is_recording)
    assert session.state().dataset.episodes_recorded == 0
    assert [event["event"] for event in _log(seeded) if event["event"] in {"save", "discard"}] == ["discard"]

    await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)
    await asyncio.sleep(0.2)
    assert (await runner.stop_trial(seeded.project_id, evaluation.id, 0)).episode_index == 0


async def test_a_trial_refuses_to_start_where_it_would_lose_or_mix_work(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    evaluation = await _evaluation(db_factory, seeded)
    with pytest.raises(EvaluationError, match="Load an environment"):
        await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)
    with pytest.raises(ResourceNotFoundError):
        await runner.start_trial(seeded.other_project_id, evaluation.id, 0, session.id)

    await session.load_environment(make_environment())
    pinned = await _evaluation(db_factory, seeded, environment_id=seeded.environment_id)
    with pytest.raises(EvaluationError) as refused:
        await runner.start_trial(seeded.project_id, pinned.id, 0, session.id)
    assert refused.value.error_code == "environment_mismatch"

    # An episode the operator is recording by hand is not thrown away.
    await session.load_dataset(_dataset(seeded))
    await session.set_control(TeleopControlConfig())
    await session.bus.request(
        command_key("start_episode"), StartEpisodeCommand(request_id="", task="by hand"), RecordingStatus, timeout=10
    )
    await _until(lambda: session.state().dataset.is_recording)
    with pytest.raises(EvaluationError) as refused:
        await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)
    assert refused.value.error_code == "episode_open"
    assert session.state().dataset.is_recording

    await session.bus.request(
        command_key("discard_episode"), DiscardEpisodeCommand(request_id=""), RecordingStatus, timeout=10
    )
    await _until(lambda: not session.state().dataset.is_recording)
    await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)
    with pytest.raises(EvaluationError) as refused:
        await runner.start_trial(seeded.project_id, evaluation.id, 1, session.id)
    assert refused.value.error_code == "trial_running"
    with pytest.raises(EvaluationError) as refused:
        await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialOutcome(outcome="nope"))
    assert refused.value.http_status == 400
    assert runner.running_trial(evaluation.id) == 0  # a bad score does not stop the trial


async def test_a_trial_left_running_by_a_restart_is_stopped_as_lost(
    session: RuntimeSession, registry, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)

    restarted = EvaluationRunner(registry, db=db_factory)  # knows nothing of the running trial
    with pytest.raises(EvaluationError) as refused:
        await restarted.stop_trial(seeded.project_id, evaluation.id, 0)
    assert refused.value.error_code == "trial_not_running"
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.status, trial.ended_by, trial.episode_index) == ("stopped", "session_closed", None)
    assert "not saved" in trial.error
    await runner.close()


async def test_capture_takes_the_latest_frame_of_a_session_camera(
    session: RuntimeSession, runner: EvaluationRunner, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    key = session.state().environment.cameras[0].key
    await _until(lambda: session.store.read_observation(key) is not None)
    frame = runner.capture_frame(seeded.project_id, session.id, key)
    assert frame.shape == (120, 160, 3)
    with pytest.raises(EvaluationError) as refused:
        runner.capture_frame(seeded.project_id, session.id, "nope")
    assert refused.value.error_code == "camera_not_found"


async def test_a_trial_whose_session_closes_is_stopped_as_interrupted_at_once(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=600)
    await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)

    await session.stop()  # the page lost its connection
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    read = await runner.refresh(seeded.project_id, await _read(db_factory, seeded, evaluation))
    trial = read.trials[0]
    assert (trial.status, trial.ended_by, trial.episode_index) == ("stopped", "session_closed", None)
    assert "not saved" in trial.error
    # Prepare retry: the trial runs again, unscored.
    assert (await runner.reset_trial(seeded.project_id, evaluation.id, 0)).status == "pending"


async def test_the_first_trial_keeps_the_scene_start_pose_and_reset_scene_moves_the_arm_back(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment(leader=False))  # the follower holds between trials
    evaluation = await _evaluation(db_factory, seeded)
    await _until(lambda: follower_joints(session.store) is not None)
    start = follower_joints(session.store)

    await runner.start_trial(seeded.project_id, evaluation.id, 0, session.id)
    kept = (await _read(db_factory, seeded, evaluation)).scenes[0].start
    assert kept is not None and kept.joints == start
    # The model drives the arm away from where the trial started.
    first = next(iter(start))
    await _until(lambda: follower_joints(session.store)[first] > start[first] + 3)
    await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialOutcome(outcome="timeout"))
    assert session.state().control is None

    calls: list[tuple[str, str, object]] = []

    def simulation(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.raw_path.decode(), body))
        reply: dict[str, object] = {"seed": None} if request.url.path == "/health" else {"status": "queued"}
        return httpx.Response(200, json=reply)

    done = await runner.reset_scene(
        seeded.project_id,
        evaluation.id,
        1,
        SceneReset(session_id=session.id),
        sim_url="http://sim",
        transport=httpx.MockTransport(simulation),
    )
    assert (done.arm, done.objects) == ("moved", "reset")
    assert done.moved_s >= 1.5
    assert follower_joints(session.store) == pytest.approx(start, abs=0.05)
    assert calls == [("POST", "/reset", None)]


async def test_reset_scene_puts_the_objects_back_by_seed_and_pose_and_refuses_while_something_drives(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())  # with a leader arm
    evaluation = await _evaluation(db_factory, seeded)
    pose = SimObjectPose(joint="cpu/free", position=[0.1, 0.2, 0.03], wxyz=[1, 0, 0, 0])
    scenes = [
        s.model_copy(update={"start": SceneStart(sim_seed=900004, sim_objects=[pose])}) for s in evaluation.scenes
    ]
    async with db_factory() as db:
        await EvaluationService(db).set_evaluation_scenes(seeded.project_id, evaluation.id, scenes)

    calls: list[tuple[str, str, object]] = []

    def simulation(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.raw_path.decode(), body))
        reply: dict[str, object] = {"seed": 7} if request.url.path == "/health" else {"status": "queued"}
        return httpx.Response(200, json=reply)

    reset = SceneReset(session_id=session.id, arm=False)
    transport = httpx.MockTransport(simulation)

    await session.set_control(TeleopControlConfig())
    with pytest.raises(EvaluationError) as refused:
        await runner.reset_scene(seeded.project_id, evaluation.id, 0, reset, sim_url="http://sim", transport=transport)
    assert refused.value.error_code == "control_active"
    await session.set_control(None)

    with pytest.raises(EvaluationError) as refused:
        await runner.reset_scene(
            seeded.project_id, evaluation.id, 0, SceneReset(session_id=session.id), sim_url="http://sim"
        )
    assert refused.value.error_code == "no_start_pose"

    done = await runner.reset_scene(
        seeded.project_id, evaluation.id, 0, reset, sim_url="http://sim", transport=transport
    )
    assert (done.arm, done.objects) == ("skipped", "seed_and_poses")
    assert calls == [
        ("GET", "/health", None),
        ("POST", "/seed", {"seed": 900004}),
        ("POST", "/reset", None),
        ("POST", "/seed", {"seed": 7}),
        ("POST", "/objects/cpu%2Ffree/pose", {"position": [0.1, 0.2, 0.03], "wxyz": [1.0, 0.0, 0.0, 0.0]}),
    ]


def test_capture_start_reads_the_seed_and_objects_of_a_simulation() -> None:
    status = {
        "seed": 900001,
        "objects": [
            {"joint": "battery", "position": [0.1, 0.0, 0.02], "wxyz": [1, 0, 0, 0]},
            {"joint": "broken", "position": [0.1]},
        ],
    }
    start = capture_start(None, status)
    assert start.joints is None
    assert start.sim_seed == 900001
    assert [pose.joint for pose in start.sim_objects] == ["battery"]
    assert capture_start(None, {"seed": None}).sim_seed is None
    assert move_time({"a": 0.0}, {"a": 90.0}) == 3.0
    assert move_time({"a": 0.0}, {"a": 0.1}) == 1.5
