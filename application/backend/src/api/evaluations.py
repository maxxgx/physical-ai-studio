"""Scene sets and real-robot evaluations: define scenes, plan trials, run them in a runtime session, score them.

A trial runs in a live runtime session (``session_id`` from the session's ``state`` message): see
``services/evaluation_runner.py`` for what starting and stopping one does to the session.
"""

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from fastapi.responses import FileResponse

from api.dependencies import (
    AsyncSessionDep,
    DatasetServiceDep,
    EvaluationRunnerDep,
    ModelServiceDep,
    RobotSimulationServiceDep,
    get_evaluation_service,
)
from exceptions import EvaluationError, SimulationNotServingError, SimulationNotSupportedError
from schemas.evaluation import (
    CapturedPhoto,
    CapturePhoto,
    Evaluation,
    EvaluationCreate,
    EvaluationLabel,
    EvaluationResults,
    EvaluationSummary,
    EvaluationTrial,
    EvaluationUpdate,
    LabelSuggestion,
    LabelUpdate,
    LabelWrite,
    PreparedTrial,
    RecordingsOnDelete,
    SceneReset,
    SceneResetDone,
    SceneSet,
    SceneSetWrite,
    SceneStart,
    TrialAnnotation,
    TrialAttempt,
    TrialPrepare,
    TrialScore,
    TrialStart,
)
from schemas.evaluation_draft import (
    DraftStart,
    EvaluationDraft,
    EvaluationDraftBody,
    RunAgainDraft,
    StartFailed,
    StartRefused,
)
from services.evaluation_drafts import EvaluationDraftService
from services.evaluation_runner import EvaluationRunner
from services.evaluation_service import MAX_PHOTO_BYTES, EvaluationService
from services.robot_simulation_service import RobotSimulationService
from services.scene_reset import simulation_status
from utils.jpeg import encode_jpeg_rgb

EvaluationServiceDep = Annotated[EvaluationService, Depends(get_evaluation_service)]

scene_sets = APIRouter(prefix="/api/projects/{project_id}/scene-sets", tags=["Evaluations"])
photos = APIRouter(prefix="/api/projects/{project_id}/scene-photos", tags=["Evaluations"])
evaluations = APIRouter(prefix="/api/projects/{project_id}/evaluations", tags=["Evaluations"])
drafts = APIRouter(prefix="/api/projects/{project_id}/evaluation-drafts", tags=["Evaluations"])

_ERROR = {"description": "``{error_code, message, http_status}``"}


@scene_sets.get("")
async def list_scene_sets(project_id: UUID, service: EvaluationServiceDep) -> list[SceneSet]:
    """The project's scene sets."""
    return await service.list_scene_sets(project_id)


@scene_sets.post("", status_code=status.HTTP_201_CREATED)
async def create_scene_set(project_id: UUID, scene_set: SceneSetWrite, service: EvaluationServiceDep) -> SceneSet:
    """Create a scene set; photos are added per scene afterwards."""
    return await service.create_scene_set(project_id, scene_set)


@scene_sets.get("/{scene_set_id}")
async def get_scene_set(project_id: UUID, scene_set_id: UUID, service: EvaluationServiceDep) -> SceneSet:
    """One scene set."""
    return await service.get_scene_set(project_id, scene_set_id)


@scene_sets.put("/{scene_set_id}")
async def update_scene_set(
    project_id: UUID, scene_set_id: UUID, scene_set: SceneSetWrite, service: EvaluationServiceDep
) -> SceneSet:
    """Replace the name and scenes. A scene keeps its photo by its id; evaluations keep the scenes they had."""
    return await service.update_scene_set(project_id, scene_set_id, scene_set)


@scene_sets.delete("/{scene_set_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_scene_set(project_id: UUID, scene_set_id: UUID, service: EvaluationServiceDep) -> None:
    """Delete a scene set; evaluations made from it keep their copy of its scenes."""
    await service.delete_scene_set(project_id, scene_set_id)


@scene_sets.put("/{scene_set_id}/scenes/{scene_id}/photo")
async def upload_scene_photo(
    project_id: UUID,
    scene_set_id: UUID,
    scene_id: str,
    photo: Annotated[UploadFile, File(description="A JPEG or PNG image")],
    service: EvaluationServiceDep,
) -> SceneSet:
    """Set the scene's photo from an uploaded image."""
    image = await photo.read(MAX_PHOTO_BYTES + 1)
    return await service.set_scene_photo(project_id, scene_set_id, scene_id, image)


async def _follower_simulation(
    project_id: UUID, session_id: str, runner: EvaluationRunner, simulations: RobotSimulationService
) -> str | None:
    """Where the simulation of a live session's follower serves its HTTP API; ``None`` for a real follower."""
    robot_id = runner.follower_of(project_id, session_id)
    try:
        http_url, _ = await simulations.proxy_addresses(project_id, robot_id)
    except SimulationNotSupportedError:
        return None
    return http_url


async def _capture(
    project_id: UUID, capture: CapturePhoto, runner: EvaluationRunner, simulations: RobotSimulationService
) -> tuple[bytes | None, SceneStart, dict[str, bytes]]:
    """The camera's latest frame as a JPEG (``None`` with ``photo: false``), how the scene starts now (the
    follower, a simulation's objects), and every other camera's latest frame as a JPEG, by key."""
    image: bytes | None = None
    others: dict[str, bytes] = {}
    if capture.photo:
        frame = runner.capture_frame(project_id, capture.session_id, capture.camera_key)
        image = await asyncio.to_thread(encode_jpeg_rgb, frame, 90)
        for key, other in runner.capture_frames(project_id, capture.session_id).items():
            if key != capture.camera_key:
                others[key] = await asyncio.to_thread(encode_jpeg_rgb, other, 90)
    try:
        sim_url = await _follower_simulation(project_id, capture.session_id, runner, simulations)
    except (SimulationNotServingError, EvaluationError):
        sim_url = None
    status = await simulation_status(sim_url) if sim_url is not None else None
    return image, runner.capture_start(project_id, capture.session_id, status), others


@scene_sets.post("/{scene_set_id}/scenes/{scene_id}/photo/capture")
async def capture_scene_photo(
    project_id: UUID,
    scene_set_id: UUID,
    scene_id: str,
    capture: CapturePhoto,
    service: EvaluationServiceDep,
    runner: EvaluationRunnerDep,
    simulations: RobotSimulationServiceDep,
) -> SceneSet:
    """Set the scene's photo from the latest frame of a camera of a live runtime session, and its start pose.

    Every capture stores a new photo; the one it replaces stays while an evaluation shows it. With ``photo: false``
    only the start pose is replaced (Replace with current pose).
    """
    image, start, others = await _capture(project_id, capture, runner, simulations)
    if image is None:
        return await service.set_scene_start(project_id, scene_set_id, scene_id, start)
    frames = {key: EvaluationService.store_draft_photo(project_id, jpeg) for key, jpeg in others.items()}
    return await service.set_scene_photo(
        project_id, scene_set_id, scene_id, image, start, camera=capture.camera_key, camera_photos=frames
    )


@scene_sets.delete("/{scene_set_id}/scenes/{scene_id}/photo")
async def delete_scene_photo(
    project_id: UUID, scene_set_id: UUID, scene_id: str, service: EvaluationServiceDep
) -> SceneSet:
    """Remove the scene's photo."""
    return await service.clear_scene_photo(project_id, scene_set_id, scene_id)


@photos.post("/capture", status_code=status.HTTP_201_CREATED)
async def capture_draft_photo(
    project_id: UUID, capture: CapturePhoto, runner: EvaluationRunnerDep, simulations: RobotSimulationServiceDep
) -> CapturedPhoto:
    """Take a photo for a scene that is not saved yet, from a camera of a live runtime session.

    Nothing is saved to a scene set: send ``photo`` and ``start`` with the scene when the set is saved. A photo no
    scene takes is removed after a day.
    """
    image, start, others = await _capture(project_id, capture, runner, simulations)
    if image is None:
        return CapturedPhoto(photo=None, start=start)
    photo = EvaluationService.store_draft_photo(project_id, image)
    frames = {key: EvaluationService.store_draft_photo(project_id, jpeg) for key, jpeg in others.items()}
    return CapturedPhoto(
        photo=photo, start=start, camera_key=capture.camera_key, camera_photos={**frames, capture.camera_key: photo}
    )


@photos.get("/{photo}", response_class=FileResponse)
async def get_scene_photo(project_id: UUID, photo: str) -> FileResponse:
    """A scene photo, by the ``photo`` of a scene in a scene set or an evaluation. Photos never change."""
    path = EvaluationService.photo_path(project_id, photo)
    return FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})


@evaluations.get("")
async def list_evaluations(project_id: UUID, service: EvaluationServiceDep) -> list[EvaluationSummary]:
    """The project's evaluations, without their trials."""
    return await service.list_evaluations(project_id)


@evaluations.post("", status_code=status.HTTP_201_CREATED)
async def create_evaluation(
    project_id: UUID,
    evaluation: EvaluationCreate,
    service: EvaluationServiceDep,
    models: ModelServiceDep,
    datasets: DatasetServiceDep,
) -> Evaluation:
    """Plan an evaluation: copy the scene set's scenes and fix the trial schedule."""
    return await service.create_evaluation(project_id, evaluation, models, datasets)


@evaluations.get("/label-suggestions")
async def get_label_suggestions(project_id: UUID, service: EvaluationServiceDep) -> list[LabelSuggestion]:
    """The labels the project's evaluations have, one per name, the latest evaluation's first: setup offers them.

    Each evaluation keeps its own copy of the labels it takes; there is no project list of labels to manage.
    """
    return await service.label_suggestions(project_id)


@evaluations.get("/{evaluation_id}")
async def get_evaluation(
    project_id: UUID, evaluation_id: UUID, service: EvaluationServiceDep, runner: EvaluationRunnerDep
) -> Evaluation:
    """An evaluation with its trials, in schedule order.

    A trial whose runtime session closed while it ran reads ``stopped`` by ``session_closed``, without an episode.
    """
    return await runner.refresh(project_id, await service.get_evaluation(project_id, evaluation_id))


@evaluations.patch("/{evaluation_id}")
async def update_evaluation(
    project_id: UUID,
    evaluation_id: UUID,
    update: EvaluationUpdate,
    service: EvaluationServiceDep,
    runner: EvaluationRunnerDep,
) -> Evaluation:
    """Rename, change the operator or notes, or finish the evaluation (``finished_early`` while trials are pending)."""
    if update.status == "finished" and runner.running_trial(evaluation_id) is not None:
        raise EvaluationError("A trial is in progress; stop it first.", error_code="trial_running")
    return await runner.refresh(project_id, await service.update_evaluation(project_id, evaluation_id, update))


@evaluations.delete(
    "/{evaluation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={409: {"description": "``trial_running``; ``ownership_unknown`` for ``recordings=delete``"}},
)
async def delete_evaluation(
    project_id: UUID,
    evaluation_id: UUID,
    service: EvaluationServiceDep,
    runner: EvaluationRunnerDep,
    recordings: RecordingsOnDelete = "keep",
) -> None:
    """Delete an evaluation and its trials. Its recordings are kept (``kind=evaluation``, listed as from a deleted
    evaluation); ``recordings=delete`` is refused until an ownership check exists."""
    if recordings == "delete":
        raise EvaluationError(
            "Whether anything else uses these recordings is not checked yet; keep them.",
            error_code="ownership_unknown",
        )
    if runner.running_trial(evaluation_id) is not None:
        raise EvaluationError("A trial is running; stop it first.", error_code="trial_running")
    await service.delete_evaluation(project_id, evaluation_id)


@evaluations.post(
    "/{evaluation_id}/run-again",
    status_code=status.HTTP_201_CREATED,
    responses={404: _ERROR},
)
async def run_again(project_id: UUID, evaluation_id: UUID, session: AsyncSessionDep) -> RunAgainDraft:
    """A new draft that runs this evaluation again: its scenes as run, models, format, device, control and labels.

    ``scene_set`` says whether the scene set changed since (*As run then · 3 | As it is now · 2*).
    """
    return await EvaluationDraftService(session).run_again(project_id, evaluation_id)


@evaluations.put(
    "/{evaluation_id}/setup",
    responses={
        400: {"model": StartRefused, "description": "``start_refused`` with ``problems``"},
        404: _ERROR,
        409: {"description": "``trial_running``"},
    },
)
async def update_evaluation_setup(
    project_id: UUID,
    evaluation_id: UUID,
    body: EvaluationDraftBody,
    session: AsyncSessionDep,
    runner: EvaluationRunnerDep,
) -> Evaluation:
    """Edit an existing evaluation's setup in place while preserving scored/stopped/skipped trials."""
    if runner.running_trial(evaluation_id) is not None:
        raise EvaluationError("A trial is running; stop it first.", error_code="trial_running")
    return await EvaluationDraftService(session).update_setup(project_id, evaluation_id, body)


@evaluations.post(
    "/{evaluation_id}/reset-to-draft",
    status_code=status.HTTP_201_CREATED,
    responses={404: _ERROR, 409: {"description": "``trial_running``"}},
)
async def reset_to_draft(
    project_id: UUID,
    evaluation_id: UUID,
    session: AsyncSessionDep,
    service: EvaluationServiceDep,
    runner: EvaluationRunnerDep,
) -> RunAgainDraft:
    """Clone an evaluation's settings into a new editable draft and delete the existing evaluation's trial data.

    Recorded episodes in the dataset are preserved (marked as from a reset/deleted evaluation). Refused with 409
    ``trial_running`` while a trial is in progress.
    """
    if runner.running_trial(evaluation_id) is not None:
        raise EvaluationError("A trial is running; stop it first.", error_code="trial_running")
    draft = await EvaluationDraftService(session).run_again(project_id, evaluation_id, clear_clone_of=True)
    await service.delete_evaluation(project_id, evaluation_id)
    return draft


@evaluations.post("/{evaluation_id}/models/{model_id}/skip", responses={404: _ERROR, 409: _ERROR})
async def skip_model(project_id: UUID, evaluation_id: UUID, model_id: UUID, runner: EvaluationRunnerDep) -> Evaluation:
    """Skip a model's pending trials (its export would not load): they become ``skipped`` and never run."""
    return await runner.skip_model(project_id, evaluation_id, model_id)


@evaluations.get("/{evaluation_id}/results")
async def get_evaluation_results(
    project_id: UUID, evaluation_id: UUID, service: EvaluationServiceDep
) -> EvaluationResults:
    """Success per model and scene, and per model, over the scored trials, with 95 % Wilson intervals."""
    return await service.results(project_id, evaluation_id)


@evaluations.post(
    "/{evaluation_id}/trials/{index}/prepare",
    responses={409: {"description": "``trial_not_pending``; ``model_load_failed`` (with its message)"}},
)
async def prepare_trial(
    project_id: UUID, evaluation_id: UUID, index: int, prepare: TrialPrepare, runner: EvaluationRunnerDep
) -> PreparedTrial:
    """Load the trial's dataset and model into the session (idempotent), so Start only has to start."""
    return await runner.prepare_trial(project_id, evaluation_id, index, prepare.session_id)


@evaluations.post(
    "/{evaluation_id}/trials/{index}/start",
    responses={
        409: {
            "model": StartFailed,
            "description": (
                "``start_failed`` (with ``half``: the follower holds, the trial stays pending, same attempt); "
                "``model_not_ready``, ``session_busy``, ``environment_mismatch``, ``episode_open``, ``stale_attempt``"
            ),
        }
    },
)
async def start_trial(
    project_id: UUID, evaluation_id: UUID, index: int, start: TrialStart, runner: EvaluationRunnerDep
) -> EvaluationTrial:
    """Start the prepared trial: the episode opens and the model drives, acknowledged together.

    The response is that acknowledgement: the trial runs, and its ``started_at`` (the clock) is the ack time.
    """
    return await runner.start_trial(
        project_id,
        evaluation_id,
        index,
        start.session_id,
        start.attempt,
        request_id=start.request_id,
        prepare_token=start.prepare_token,
    )


@evaluations.post("/{evaluation_id}/trials/{index}/stop")
async def stop_trial(project_id: UUID, evaluation_id: UUID, index: int, runner: EvaluationRunnerDep) -> EvaluationTrial:
    """Hold the follower, then save the running trial's episode in the background; score it next."""
    return await runner.stop_trial(project_id, evaluation_id, index)


@evaluations.post("/{evaluation_id}/trials/{index}/result")
async def score_trial(
    project_id: UUID, evaluation_id: UUID, index: int, score: TrialScore, runner: EvaluationRunnerDep
) -> EvaluationTrial:
    """Score the trial Success or Fail, with its labels and note if sent.

    A running trial is stopped first: the response comes once the follower holds (``held_at``, ``live.phase``
    ``saving``), before the episode is saved. A trial that ended can be re-scored only while it is ``editable`` (the
    latest, until the next Start): else ``409 trial_locked``; Success with the Timeout label is ``400
    timeout_success``.
    """
    return await runner.score_trial(project_id, evaluation_id, index, score)


@evaluations.patch("/{evaluation_id}/trials/{index}")
async def annotate_trial(
    project_id: UUID, evaluation_id: UUID, index: int, annotation: TrialAnnotation, service: EvaluationServiceDep
) -> EvaluationTrial:
    """Set the labels or note of a trial that runs, or of the ``editable`` one (else ``409 trial_locked``).

    A running trial keeps running; a result stays.
    """
    return await service.annotate_trial(project_id, evaluation_id, index, annotation)


@evaluations.post("/{evaluation_id}/labels", status_code=status.HTTP_201_CREATED)
async def add_label(
    project_id: UUID, evaluation_id: UUID, label: LabelWrite, service: EvaluationServiceDep
) -> EvaluationLabel:
    """Add a label to this evaluation."""
    return await service.add_label(project_id, evaluation_id, label)


@evaluations.patch("/{evaluation_id}/labels/{label_id}")
async def update_label(
    project_id: UUID, evaluation_id: UUID, label_id: UUID, update: LabelUpdate, service: EvaluationServiceDep
) -> EvaluationLabel:
    """Rename this evaluation's label, or change its colour or key. Other evaluations keep their own labels."""
    return await service.update_label(project_id, evaluation_id, label_id, update)


@evaluations.post("/{evaluation_id}/trials/{index}/abort")
async def abort_trial(
    project_id: UUID, evaluation_id: UUID, index: int, abort: TrialAttempt, runner: EvaluationRunnerDep
) -> EvaluationTrial:
    """Abort the running attempt, not scored: the follower holds, then its episode is discarded; it runs again.

    Returns once the follower holds. Esc and Stop and leave both abort. Refused (409) once that attempt is no longer
    running, e.g. the time limit scored it first.
    """
    return await runner.abort_trial(
        project_id, evaluation_id, index, abort.attempt, request_id=abort.request_id, session_id=abort.session_id
    )


@evaluations.post("/{evaluation_id}/trials/{index}/reset")
async def reset_trial(
    project_id: UUID, evaluation_id: UUID, index: int, reset: TrialAttempt, runner: EvaluationRunnerDep
) -> EvaluationTrial:
    """Reset a trial back to pending to re-run it (works for unscored or previously scored trials)."""
    if reset.attempt is None:
        raise EvaluationError("Send the attempt to run again.", error_code="attempt_required", http_status=400)
    return await runner.reset_trial(project_id, evaluation_id, index, reset.attempt)


@evaluations.post("/{evaluation_id}/trials/{index}/reset-scene")
async def reset_scene(
    project_id: UUID,
    evaluation_id: UUID,
    index: int,
    request: SceneReset,
    runner: EvaluationRunnerDep,
    simulations: RobotSimulationServiceDep,
) -> SceneResetDone:
    """Reset a trial's scene: move the follower smoothly to the scene's start pose, and (for simulations) reset objects.

    Works on both real arms (arm move only; ``objects=True`` is refused) and simulated followers, while nothing drives
    the arm.
    """
    sim_url = await _follower_simulation(project_id, request.session_id, runner, simulations)
    if sim_url is None and request.objects:
        raise EvaluationError(
            "The follower is a real arm: only the arm pose can be reset automatically (put objects back by hand).",
            error_code="not_simulated",
        )
    return await runner.reset_scene(project_id, evaluation_id, index, request, sim_url=sim_url)


@drafts.put("/{draft_id}", responses={409: {"description": "``draft_submitted``: a started draft is read-only"}})
async def save_draft(
    project_id: UUID, draft_id: UUID, body: EvaluationDraftBody, session: AsyncSessionDep
) -> EvaluationDraft:
    """Create or replace the setup draft with this id (the client picks it). Saved as typed; ``problems`` lists
    what Start would refuse."""
    return await EvaluationDraftService(session).save(project_id, draft_id, body)


@drafts.get("/{draft_id}", responses={404: _ERROR})
async def get_draft(project_id: UUID, draft_id: UUID, session: AsyncSessionDep) -> EvaluationDraft:
    """A setup draft; ``submitted_evaluation_id`` is set once it started."""
    return await EvaluationDraftService(session).get(project_id, draft_id)


@drafts.post(
    "/{draft_id}/start",
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": Evaluation, "description": "Already started: the same evaluation"},
        400: {"model": StartRefused, "description": "Every problem, by field"},
    },
)
async def start_draft(
    project_id: UUID,
    draft_id: UUID,
    start: DraftStart,
    session: AsyncSessionDep,
    response: Response,
    runner: EvaluationRunnerDep,
) -> Evaluation:
    """Start the evaluation: its recording (``kind=evaluation``) and the evaluation are made in one transaction.

    Keyed by the draft id: a repeat returns the evaluation already started (200). ``body_hash`` must be the
    draft's current one: else ``409 draft_changed``, nothing started.
    """
    evaluation, created = await EvaluationDraftService(session).start(project_id, draft_id, start.body_hash)
    if not created:
        response.status_code = status.HTTP_200_OK
    return await runner.refresh(project_id, evaluation)
