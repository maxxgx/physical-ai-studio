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
from uuid import uuid4

import httpx
import pytest
from sqlalchemy.exc import IntegrityError

from exceptions import EvaluationError, ResourceNotFoundError
from repositories.evaluation_repo import EvaluationRepository, TrialWrite
from runtime_session.bus import command_key
from runtime_session.session import RuntimeSession
from schemas.dataset import Dataset
from schemas.evaluation import (
    EvaluationCreate,
    EvaluationLabel,
    EvaluationModel,
    LabelWrite,
    Scene,
    SceneReset,
    SceneSetWrite,
    SceneStart,
    SimObjectPose,
    TrialAnnotation,
    TrialScore,
)
from schemas.runtime_session import DiscardEpisodeCommand, ModelControlConfig, StartEpisodeCommand, TeleopControlConfig
from services.dataset_service import DatasetService
from services.evaluation_runner import EvaluationRunner
from services.evaluation_service import EvaluationService
from services.model_service import ModelService
from services.scene_reset import capture_start, follower_joints, move_time
from tests.runtime_session.fixtures import make_environment
from tests.workers.fake_dataset import recording_log
from workers.dataset_worker import RecordingStatus

if TYPE_CHECKING:
    from schemas.evaluation import Evaluation, EvaluationTrial

    from .conftest import Seeded

PROMPT = "Put the battery in the blue box"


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


async def _go(runner: EvaluationRunner, project_id, evaluation_id, index: int, session_id: str):
    """Prepare, then Start, as the run page does."""
    prepared = await runner.prepare_trial(project_id, evaluation_id, index, session_id)
    return await runner.start_trial(
        project_id,
        evaluation_id,
        index,
        session_id,
        request_id=uuid4().hex[:12],
        prepare_token=prepared.prepare_token,
    )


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
    evaluation = await _evaluation(
        db_factory, seeded, labels=[LabelWrite(name="Slip", key="d"), LabelWrite(name="Regrasp")]
    )
    slip, regrasp, timeout = (label.id for label in evaluation.labels)
    f, h = seeded.model_ids

    started = await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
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

    # A label tapped while the model drives: the trial keeps running and recording.
    async with db_factory() as db:
        tapped = await EvaluationService(db).annotate_trial(
            seeded.project_id, evaluation.id, 0, TrialAnnotation(attempt=1, add_label_ids=[slip])
        )
    assert (tapped.status, tapped.label_ids, tapped.result) == ("running", [slip], None)
    assert runner.running_trial(evaluation.id) == 0
    assert session.state().dataset.is_recording

    # S: Success holds the arm at once and is scored on the hold; the episode saves after; the label stays.
    scored = await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    assert (scored.status, scored.result, scored.label_ids) == ("scored", "success", [slip])
    assert (scored.ended_by, scored.error) == ("operator", None)
    assert scored.held_at is not None
    assert session.state().control is None  # held: the leader takes over only through a takeover
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    assert session.state().dataset.episodes_recorded == 1
    assert (await _read(db_factory, seeded, evaluation)).trials[0].episode_index == 0

    # The next trial swaps the model, records the next episode, and is stopped first, then scored.
    await _go(runner, seeded.project_id, evaluation.id, 1, session.id)
    assert session.state().model.model_id == h
    await asyncio.sleep(0.3)
    stopped = await runner.stop_trial(seeded.project_id, evaluation.id, 1)
    assert (stopped.status, stopped.result) == ("stopped", None)
    assert session.state().control is None
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    assert (await _read(db_factory, seeded, evaluation)).trials[1].episode_index == 1
    await runner.score_trial(
        seeded.project_id,
        evaluation.id,
        1,
        TrialScore(result="fail", label_ids=[regrasp, slip], notes="Bumped the box", attempt=1),
    )

    events = _log(seeded)
    assert [event["task"] for event in events if event["event"] == "first_frame"] == [PROMPT, PROMPT]
    assert [event["event"] for event in events if event["event"] in {"save", "discard"}] == ["save", "save"]

    done = await _read(db_factory, seeded, evaluation)
    assert (done.status, done.n_scored) == ("finished", 2)
    assert done.started_at is not None and done.finished_at is not None
    # Labels read in the evaluation's order, whatever order they were sent in.
    assert (done.trials[1].result, done.trials[1].label_ids, done.trials[1].notes) == (
        "fail",
        [slip, regrasp],
        "Bumped the box",
    )
    # Edit [E] corrects any previously scored trial between trials (labels, score, note).
    async with db_factory() as db:
        corrected = await EvaluationService(db).trial_scored(
            seeded.project_id, done, done.trials[1], TrialScore(result="success", notes="Fell out after", attempt=1)
        )
    assert (corrected.result, corrected.label_ids, corrected.notes, corrected.episode_index) == (
        "success",
        [slip, regrasp],
        "Fell out after",
        1,
    )
    async with db_factory() as db:
        results = await EvaluationService(db).results(seeded.project_id, evaluation.id)
    assert [(m.name, m.n, m.successes) for m in results.models] == [("F", 1, 1), ("H", 1, 1)]
    assert results.models[1].labels == {str(slip): 1, str(regrasp): 1}
    assert str(timeout) not in results.models[1].labels


async def test_the_time_limit_saves_the_episode_and_hands_back(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment(leader=False))  # no leader: the follower holds afterwards
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=1.0)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    assert isinstance(session.state().control, ModelControlConfig)

    timeout = evaluation.labels[-1]
    assert (timeout.name, timeout.builtin) == ("Timeout", "timeout")
    await _until(lambda: runner.running_trial(evaluation.id) is None, within=15)
    # Stopped and scored in one commit: never read stopped, waiting for the score.
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.status, trial.ended_by, trial.episode_index) == ("scored", "time_limit", 0)
    assert (trial.result, trial.label_ids) == ("fail", [timeout.id])
    assert session.state().control is None
    assert (trial.ended_at - trial.started_at).total_seconds() >= 1.0
    # The operator corrects it afterwards; that the time ran out stays on the trial.
    scored = await runner.score_trial(
        seeded.project_id, evaluation.id, 0, TrialScore(result="success", label_ids=[], attempt=1)
    )
    assert (scored.result, scored.label_ids, scored.ended_by) == ("success", [], "time_limit")


async def test_reset_discards_the_running_episode_and_the_trial_can_run_again(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, labels=[LabelWrite(name="Slip")])
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    async with db_factory() as db:
        await EvaluationService(db).annotate_trial(
            seeded.project_id,
            evaluation.id,
            0,
            TrialAnnotation(attempt=1, add_label_ids=[evaluation.labels[0].id], notes="x"),  # Slip, not Timeout
        )
    await asyncio.sleep(0.2)
    # Abort (Esc): not scored, counted apart, and run again; its labels and note go with the attempt.
    reset = await runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1)
    assert (reset.status, reset.started_at, reset.result, reset.aborts) == ("pending", None, None, 1)
    read = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (read.label_ids, read.notes, read.aborts) == ([], "", 1)
    assert session.state().control is None
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    await _until(lambda: not session.state().dataset.is_recording)
    assert session.state().dataset.episodes_recorded == 0
    assert [event["event"] for event in _log(seeded) if event["event"] in {"save", "discard"}] == ["discard"]

    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await asyncio.sleep(0.2)
    await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=2))
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    async with db_factory() as db:
        results = await EvaluationService(db).results(seeded.project_id, evaluation.id)
    # 1/1 succeeded · 1 aborted: the aborted attempt is not in the denominator.
    assert (results.models[0].n, results.models[0].successes, results.models[0].aborted) == (1, 1, 1)
    assert (await _read(db_factory, seeded, evaluation)).trials[0].episode_index == 0


async def test_a_trial_refuses_to_start_where_it_would_lose_or_mix_work(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    evaluation = await _evaluation(db_factory, seeded)
    with pytest.raises(EvaluationError, match="Load an environment"):
        await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    with pytest.raises(ResourceNotFoundError):
        await _go(runner, seeded.other_project_id, evaluation.id, 0, session.id)

    await session.load_environment(make_environment())
    pinned = await _evaluation(db_factory, seeded, environment_id=seeded.environment_id)
    with pytest.raises(EvaluationError) as refused:
        await _go(runner, seeded.project_id, pinned.id, 0, session.id)
    assert refused.value.error_code == "environment_mismatch"

    # An episode the operator is recording by hand is not thrown away.
    await session.load_dataset(_dataset(seeded))
    await session.set_control(TeleopControlConfig())
    await session.bus.request(
        command_key("start_episode"), StartEpisodeCommand(request_id="", task="by hand"), RecordingStatus, timeout=10
    )
    await _until(lambda: session.state().dataset.is_recording)
    with pytest.raises(EvaluationError) as refused:
        await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    assert refused.value.error_code == "episode_open"
    assert session.state().dataset.is_recording

    await session.bus.request(
        command_key("discard_episode"), DiscardEpisodeCommand(request_id=""), RecordingStatus, timeout=10
    )
    await _until(lambda: not session.state().dataset.is_recording)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    with pytest.raises(EvaluationError) as refused:
        await _go(runner, seeded.project_id, evaluation.id, 1, session.id)
    assert refused.value.error_code == "trial_running"
    with pytest.raises(EvaluationError) as refused:
        await runner.score_trial(
            seeded.project_id,
            evaluation.id,
            0,
            TrialScore(result="fail", label_ids=[seeded.other_project_id], attempt=1),
        )
    assert refused.value.http_status == 400
    assert runner.running_trial(evaluation.id) == 0  # a bad score does not stop the trial


async def test_a_trial_left_running_by_a_restart_is_stopped_once_and_runs_again(
    session: RuntimeSession, registry, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)

    restarted = EvaluationRunner(registry, db=db_factory)  # knows nothing of the running trial
    with pytest.raises(EvaluationError) as refused:
        await restarted.stop_trial(seeded.project_id, evaluation.id, 0)
    assert refused.value.error_code == "trial_not_running"
    read = await _read(db_factory, seeded, evaluation)
    trial = read.trials[0]
    assert (trial.status, trial.aborts, trial.result, trial.episode_index) == ("pending", 1, None, None)
    assert read.next_trial == 0  # Resume runs it again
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


async def test_a_trial_whose_session_closes_is_stopped_once_and_pending_at_once(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=600)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)

    await session.stop()  # the page lost its connection
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    read = await runner.refresh(seeded.project_id, await _read(db_factory, seeded, evaluation))
    trial = read.trials[0]
    # Stopped once (counted apart, never scored) and pending again, so Resume runs it.
    assert (trial.status, trial.aborts, trial.result, trial.episode_index) == ("pending", 1, None, None)
    assert read.next_trial == 0
    async with db_factory() as db:
        interrupted = await EvaluationService(db).results(seeded.project_id, evaluation.id)
    assert (interrupted.models[0].n, interrupted.models[0].aborted) == (0, 1)
    # An interrupted attempt is not a test: it cannot be scored.
    with pytest.raises(EvaluationError) as refused:
        await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    assert refused.value.error_code == "trial_not_run"


async def test_a_trial_never_writes_the_start_pose_and_reset_scene_moves_the_arm_back(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment(leader=False))  # the follower holds between trials
    evaluation = await _evaluation(db_factory, seeded)
    await _until(lambda: follower_joints(session.store) is not None)
    start = follower_joints(session.store)

    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    # The snapshot is frozen: a trial never makes up a start pose (the trial's offset reads "Not measured").
    assert (await _read(db_factory, seeded, evaluation)).scenes[0].start is None
    scenes = [s.model_copy(update={"start": SceneStart(joints=start)}) for s in evaluation.scenes]
    async with db_factory() as db:  # as the scene editor would have captured it
        await EvaluationService(db).set_evaluation_scenes(seeded.project_id, evaluation.id, scenes)
    # The model drives the arm away from where the trial started.
    first = next(iter(start))
    await _until(lambda: follower_joints(session.store)[first] > start[first] + 3)
    await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="fail", attempt=1))
    assert session.state().control is None
    await _until(lambda: runner.running_trial(evaluation.id) is None)  # its episode saved: nothing records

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

    # Real-arm arm-only reset (sim_url=None, objects=False) also moves the held follower cleanly.
    done_real = await runner.reset_scene(
        seeded.project_id,
        evaluation.id,
        1,
        SceneReset(session_id=session.id, arm=True, objects=False),
        sim_url=None,
    )
    assert (done_real.arm, done_real.objects) == ("moved", "skipped")
    assert done_real.moved_s >= 1.5
    assert follower_joints(session.store) == pytest.approx(start, abs=0.05)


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


async def _annotate(db_factory, seeded: Seeded, evaluation: Evaluation, index: int, **annotation) -> EvaluationTrial:
    async with db_factory() as db:
        return await EvaluationService(db).annotate_trial(
            seeded.project_id, evaluation.id, index, TrialAnnotation(**annotation)
        )


async def test_late_and_reversed_label_taps_change_only_their_label_and_never_the_result(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, labels=[LabelWrite(name="Slip"), LabelWrite(name="Regrasp")])
    slip, regrasp, _ = (label.id for label in evaluation.labels)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[slip])

    # S is result-only: it keeps the label tapped before it.
    scored = await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    assert (scored.result, scored.label_ids) == ("success", [slip])
    # A tap that arrives after S (sent before it) still lands on that attempt, and only adds its own label;
    # a "Slip off" overtaken by it removes Slip and nothing else.
    late = await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[regrasp])
    assert late.label_ids == [slip, regrasp]
    reversed_ = await _annotate(db_factory, seeded, evaluation, 0, attempt=1, remove_label_ids=[slip])
    assert (reversed_.result, reversed_.label_ids) == ("success", [regrasp])
    with pytest.raises(EvaluationError) as refused:
        await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[slip], remove_label_ids=[slip])
    assert refused.value.error_code == "label_conflict"


async def test_a_tap_sent_for_an_aborted_attempt_never_reaches_the_next_one(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, labels=[LabelWrite(name="Slip")])
    slip = evaluation.labels[0].id
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1)

    with pytest.raises(EvaluationError) as refused:
        await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[slip], notes="late")
    assert refused.value.error_code == "trial_not_run"
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    with pytest.raises(EvaluationError) as refused:
        await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[slip], notes="late")
    assert refused.value.error_code == "stale_attempt"
    # A score for the aborted attempt neither stops nor scores the new one.
    with pytest.raises(EvaluationError) as refused:
        await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="fail", attempt=1))
    assert refused.value.error_code == "stale_attempt"
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.status, trial.attempt, trial.label_ids, trial.notes) == ("running", 2, [], "")
    assert runner.running_trial(evaluation.id) == 0


async def test_a_tap_after_the_time_limit_keeps_timeout(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=0.5, labels=[LabelWrite(name="Slip")])
    slip, timeout = (label.id for label in evaluation.labels)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)

    async def scored() -> bool:
        return (await _read(db_factory, seeded, evaluation)).trials[0].status == "scored"

    deadline = time.monotonic() + 15
    while not await scored():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.05)
    tapped = await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[slip])
    assert (tapped.result, tapped.label_ids) == ("fail", [slip, timeout])


async def test_success_with_timeout_is_refused_and_the_trial_keeps_running(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=600)
    timeout = evaluation.labels[-1].id
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    with pytest.raises(EvaluationError) as refused:
        await runner.score_trial(
            seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1, add_label_ids=[timeout])
        )
    assert refused.value.error_code == "timeout_label_builtin"
    # Refused before the stop: the model still drives and records.
    assert runner.running_trial(evaluation.id) == 0
    assert session.state().dataset.is_recording
    scored = await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    assert (scored.result, scored.label_ids, scored.ended_by) == ("success", [], "operator")


async def test_the_time_limit_does_not_score_a_trial_whose_episode_was_not_saved(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=0.5)
    ended = EvaluationRunner._ended

    async def unsaved(self, running):
        await ended(self, running)
        return None, "The episode was not saved: disk full"

    with patch.object(EvaluationRunner, "_ended", unsaved):
        await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
        await _until(lambda: runner.running_trial(evaluation.id) is None, within=15)
        await asyncio.sleep(0.3)
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.status, trial.ended_by, trial.result, trial.label_ids) == ("stopped", "time_limit", None, [])
    assert "disk full" in trial.error
    # The operator decides.
    scored = await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="fail", attempt=1))
    assert scored.result == "fail"


async def test_a_failed_label_write_rolls_the_whole_score_back(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await runner.stop_trial(seeded.project_id, evaluation.id, 0)

    async with db_factory() as db:
        repo = EvaluationRepository(db, seeded.project_id)
        with pytest.raises(IntegrityError):  # no such label: the link row breaks its foreign key
            await repo.write_trial(
                evaluation.id,
                0,
                TrialWrite(
                    statuses=frozenset({"stopped"}),
                    attempt=1,
                    values={"status": "scored", "result": "success"},
                    label_ids=[uuid4()],
                    notes="never",
                    finish_when_scored=True,
                ),
            )
    read = await _read(db_factory, seeded, evaluation)
    assert (read.trials[0].status, read.trials[0].result, read.trials[0].notes) == ("stopped", None, "")
    assert read.status == "running"


async def _final_trial_running(runner, session, db_factory, seeded: Seeded) -> Evaluation:
    """An evaluation of two trials, the first scored and the last running with a 0.3 s time limit."""
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=0.3)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    await _go(runner, seeded.project_id, evaluation.id, 1, session.id)
    return evaluation


async def test_an_abort_queued_behind_the_time_limit_never_resets_the_scored_final_trial(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    evaluation = await _final_trial_running(runner, session, db_factory, seeded)
    lock = runner._locks[evaluation.id]
    await lock.acquire()
    await asyncio.sleep(0.6)  # the time limit fired and waits for the lock first
    abort = asyncio.create_task(runner.abort_trial(seeded.project_id, evaluation.id, 1, attempt=1))
    await asyncio.sleep(0.05)
    lock.release()
    with pytest.raises(EvaluationError) as refused:
        await abort
    assert refused.value.error_code in {"trial_stopping", "trial_scored"}  # held by the time limit, then scored
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    done = await _read(db_factory, seeded, evaluation)
    timeout = evaluation.labels[-1].id
    assert (done.trials[1].status, done.trials[1].result, done.trials[1].label_ids) == ("scored", "fail", [timeout])
    assert (done.status, done.next_trial) == ("finished", None)


async def test_an_abort_ahead_of_the_time_limit_wins_and_the_timer_changes_nothing(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    evaluation = await _final_trial_running(runner, session, db_factory, seeded)
    lock = runner._locks[evaluation.id]
    await lock.acquire()
    abort = asyncio.create_task(runner.abort_trial(seeded.project_id, evaluation.id, 1, attempt=1))
    await asyncio.sleep(0.6)  # the time limit fires and queues behind the Abort
    lock.release()
    aborted = await abort
    assert (aborted.status, aborted.aborts, aborted.result) == ("pending", 1, None)
    await asyncio.sleep(0.3)
    done = await _read(db_factory, seeded, evaluation)
    assert (done.trials[1].status, done.trials[1].result, done.trials[1].label_ids) == ("pending", None, [])
    assert (done.status, done.next_trial) == ("running", 1)
    await _go(runner, seeded.project_id, evaluation.id, 1, session.id)  # it runs again


async def test_a_label_tap_paused_after_its_read_cannot_land_on_the_next_attempt(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    """The attempt is checked in the write itself, not only when the request read the trial."""
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, labels=[LabelWrite(name="Slip")])
    slip = evaluation.labels[0].id
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)

    reached, go = asyncio.Event(), asyncio.Event()
    write = EvaluationRepository.write_trial

    async def paused(self, *args, **kwargs):
        reached.set()
        await go.wait()
        return await write(self, *args, **kwargs)

    with patch.object(EvaluationRepository, "write_trial", paused):
        tap = asyncio.create_task(_annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[slip]))
        await reached.wait()  # the request has read the trial running, attempt 1
        await runner.abort_trial(seeded.project_id, evaluation.id, 0, attempt=1)
        await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
        go.set()
        with pytest.raises(EvaluationError) as refused:
            await tap
    assert refused.value.error_code == "stale_attempt"
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.attempt, trial.status, trial.label_ids) == (2, "running", [])


async def test_every_write_raises_the_revision(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, labels=[LabelWrite(name="Slip")])
    started = await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    tapped = await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[evaluation.labels[0].id])
    scored = await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="fail", attempt=1))
    await _until(lambda: runner.running_trial(evaluation.id) is None)
    read = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert started.revision < tapped.revision < scored.revision <= read.revision  # its episode may land after


async def test_a_failed_timeout_score_keeps_the_saved_episode_for_the_operator(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, time_limit_s=0.3)
    # A Timeout label the database does not have: the label link breaks its foreign key and the score rolls back.
    ghost = EvaluationLabel(id=uuid4(), name="Timeout", color="gray", builtin="timeout")
    with patch("services.evaluation_service.timeout_label", return_value=ghost):
        await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
        await _until(lambda: runner.running_trial(evaluation.id) is None, within=15)
    trial = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert (trial.status, trial.ended_by, trial.episode_index, trial.error, trial.result) == (
        "stopped",
        "time_limit",
        0,
        None,
        None,
    )
    refreshed = await runner.refresh(seeded.project_id, await _read(db_factory, seeded, evaluation))
    assert refreshed.trials[0].status == "stopped"  # not taken for lost
    timeout = evaluation.labels[-1].id
    scored = await runner.score_trial(
        seeded.project_id, evaluation.id, 0, TrialScore(result="fail", attempt=1, add_label_ids=[timeout])
    )
    assert (scored.result, scored.label_ids, scored.episode_index) == ("fail", [timeout], 0)


async def test_a_label_tap_during_a_stop_never_loses_its_revision(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    """The stop holds and writes, then saves: a tap while it saves stays, and the episode's write is newer still."""
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, labels=[LabelWrite(name="Slip")])
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)

    reached, go = asyncio.Event(), asyncio.Event()
    ended = EvaluationRunner._ended

    async def slow(self, running):
        reached.set()
        await go.wait()
        return await ended(self, running)

    with patch.object(EvaluationRunner, "_ended", slow):
        stopped = await runner.stop_trial(seeded.project_id, evaluation.id, 0)
        await reached.wait()  # held and written; the save waits
        tapped = await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[evaluation.labels[0].id])
        go.set()
        await _until(lambda: runner.running_trial(evaluation.id) is None)
    read = (await _read(db_factory, seeded, evaluation)).trials[0]
    assert stopped.revision < tapped.revision < read.revision
    assert read.label_ids == [evaluation.labels[0].id]


async def test_one_result_request_carries_label_changes_and_the_note(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, labels=[LabelWrite(name="Slip"), LabelWrite(name="Regrasp")])
    slip, regrasp, _ = (label.id for label in evaluation.labels)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await _annotate(db_factory, seeded, evaluation, 0, attempt=1, add_label_ids=[slip])
    scored = await runner.score_trial(
        seeded.project_id,
        evaluation.id,
        0,
        TrialScore(result="success", attempt=1, add_label_ids=[regrasp], remove_label_ids=[slip], notes="ok"),
    )
    assert (scored.result, scored.label_ids, scored.notes) == ("success", [regrasp], "ok")
    with pytest.raises(ValueError):
        TrialScore(result="fail", attempt=1, label_ids=[], add_label_ids=[slip])


async def test_a_note_only_save_keeps_a_result_corrected_elsewhere(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    await session.load_environment(make_environment())
    evaluation = await _evaluation(db_factory, seeded, labels=[LabelWrite(name="Slip")])
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="fail", attempt=1))
    # Corrected to Success elsewhere (the results page) while an editor opened on Fail is still open.
    await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    noted = await runner.score_trial(
        seeded.project_id, evaluation.id, 0, TrialScore(result=None, attempt=1, notes="Slipped at the rim")
    )
    assert (noted.result, noted.notes) == ("success", "Slipped at the rim")
    # Without a result, a trial not scored yet is refused, and a running one is never stopped.
    await _go(runner, seeded.project_id, evaluation.id, 1, session.id)
    with pytest.raises(EvaluationError) as refused:
        await runner.score_trial(seeded.project_id, evaluation.id, 1, TrialScore(result=None, attempt=1))
    assert refused.value.error_code == "result_required"


async def test_per_model_execution_override_is_used_when_starting_trial(
    session: RuntimeSession, runner: EvaluationRunner, db_factory, seeded: Seeded
) -> None:
    """When one model overrides execution (e.g. Async while default is Sync), the runner passes that override."""
    from schemas.evaluation import EvaluationControl
    from schemas.runtime_session import ExecutionConfig

    await session.load_environment(make_environment())
    async with db_factory() as db:
        service = EvaluationService(db)
        scene_set = await service.create_scene_set(
            seeded.project_id, SceneSetWrite(name="Exec mix", scenes=[Scene(name="S1", prompt=PROMPT)])
        )
        evaluation = await service.create_evaluation(
            seeded.project_id,
            EvaluationCreate(
                name="Mixed exec",
                scene_set_id=scene_set.id,
                models=[
                    EvaluationModel(model_id=seeded.model_ids[0], backend="torch"),
                    EvaluationModel(
                        model_id=seeded.model_ids[1],
                        backend="torch",
                        execution=ExecutionConfig(mode="async", request_threshold=0.75),
                    ),
                ],
                control=EvaluationControl(hz=50, execution=ExecutionConfig(mode="sync"), grace_s=0),
                dataset_id=seeded.dataset_id,
            ),
            ModelService(db),
            DatasetService(db),
        )

    # Trial 0 -> model 0 (inherits default Sync)
    await _go(runner, seeded.project_id, evaluation.id, 0, session.id)
    assert session.state().control.execution.mode == "sync"
    await runner.score_trial(seeded.project_id, evaluation.id, 0, TrialScore(result="success", attempt=1))
    await _until(lambda: runner.running_trial(evaluation.id) is None)

    # Trial 1 -> model 1 (uses its per-model Async override with threshold 0.75)
    await _go(runner, seeded.project_id, evaluation.id, 1, session.id)
    assert session.state().control.execution.mode == "async"
    assert session.state().control.execution.request_threshold == 0.75

    assert runner.running_trial(evaluation.id) == 1
