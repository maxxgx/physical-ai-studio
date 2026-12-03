"""Scene sets and real-robot evaluations: define scenes, plan trials, run them in a runtime session, score them.

A trial runs in a live runtime session (``session_id`` from the session's ``state`` message): see
``services/evaluation_runner.py`` for what starting and stopping one does to the session.
"""

import asyncio
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, UploadFile, status
from fastapi.responses import FileResponse

from api.dependencies import DatasetServiceDep, EvaluationRunnerDep, ModelServiceDep, get_evaluation_service
from exceptions import EvaluationError
from schemas.evaluation import (
    CapturePhoto,
    Evaluation,
    EvaluationCreate,
    EvaluationResults,
    EvaluationSummary,
    EvaluationTrial,
    EvaluationUpdate,
    SceneSet,
    SceneSetWrite,
    TrialOutcome,
    TrialStart,
)
from services.evaluation_service import MAX_PHOTO_BYTES, EvaluationService
from utils.jpeg import encode_jpeg_rgb

EvaluationServiceDep = Annotated[EvaluationService, Depends(get_evaluation_service)]

scene_sets = APIRouter(prefix="/api/projects/{project_id}/scene-sets", tags=["Evaluations"])
photos = APIRouter(prefix="/api/projects/{project_id}/scene-photos", tags=["Evaluations"])
evaluations = APIRouter(prefix="/api/projects/{project_id}/evaluations", tags=["Evaluations"])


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


@scene_sets.post("/{scene_set_id}/scenes/{scene_id}/photo/capture")
async def capture_scene_photo(
    project_id: UUID,
    scene_set_id: UUID,
    scene_id: str,
    capture: CapturePhoto,
    service: EvaluationServiceDep,
    runner: EvaluationRunnerDep,
) -> SceneSet:
    """Set the scene's photo from the latest frame of a camera of a live runtime session."""
    frame = runner.capture_frame(project_id, capture.session_id, capture.camera_key)
    image = await asyncio.to_thread(encode_jpeg_rgb, frame, 90)
    return await service.set_scene_photo(project_id, scene_set_id, scene_id, image)


@scene_sets.delete("/{scene_set_id}/scenes/{scene_id}/photo")
async def delete_scene_photo(
    project_id: UUID, scene_set_id: UUID, scene_id: str, service: EvaluationServiceDep
) -> SceneSet:
    """Remove the scene's photo."""
    return await service.clear_scene_photo(project_id, scene_set_id, scene_id)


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


@evaluations.get("/{evaluation_id}")
async def get_evaluation(project_id: UUID, evaluation_id: UUID, service: EvaluationServiceDep) -> Evaluation:
    """An evaluation with its trials, in schedule order."""
    return await service.get_evaluation(project_id, evaluation_id)


@evaluations.patch("/{evaluation_id}")
async def update_evaluation(
    project_id: UUID, evaluation_id: UUID, update: EvaluationUpdate, service: EvaluationServiceDep
) -> Evaluation:
    """Rename, change the operator or notes, or finish the evaluation early."""
    return await service.update_evaluation(project_id, evaluation_id, update)


@evaluations.delete("/{evaluation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_evaluation(
    project_id: UUID, evaluation_id: UUID, service: EvaluationServiceDep, runner: EvaluationRunnerDep
) -> None:
    """Delete an evaluation and its trials; the episodes they recorded stay in the dataset."""
    if runner.running_trial(evaluation_id) is not None:
        raise EvaluationError("A trial is running; stop it first.", error_code="trial_running")
    await service.delete_evaluation(project_id, evaluation_id)


@evaluations.get("/{evaluation_id}/results")
async def get_evaluation_results(
    project_id: UUID, evaluation_id: UUID, service: EvaluationServiceDep
) -> EvaluationResults:
    """Success per model and scene, and per model, over the scored trials, with 95 % Wilson intervals."""
    return await service.results(project_id, evaluation_id)


@evaluations.post("/{evaluation_id}/trials/{index}/start")
async def start_trial(
    project_id: UUID, evaluation_id: UUID, index: int, start: TrialStart, runner: EvaluationRunnerDep
) -> EvaluationTrial:
    """Run the trial in a live session: load its model if needed, drive with it, and record an episode.

    Returns once the episode records; loading a model first can take a while.
    """
    return await runner.start_trial(project_id, evaluation_id, index, start.session_id)


@evaluations.post("/{evaluation_id}/trials/{index}/stop")
async def stop_trial(project_id: UUID, evaluation_id: UUID, index: int, runner: EvaluationRunnerDep) -> EvaluationTrial:
    """Save the running trial's episode and hand the follower back (teleoperation or hold); score it next."""
    return await runner.stop_trial(project_id, evaluation_id, index)


@evaluations.post("/{evaluation_id}/trials/{index}/outcome")
async def score_trial(
    project_id: UUID, evaluation_id: UUID, index: int, outcome: TrialOutcome, runner: EvaluationRunnerDep
) -> EvaluationTrial:
    """Score the trial; a running one is stopped first. Scoring again replaces the score."""
    return await runner.score_trial(project_id, evaluation_id, index, outcome)


@evaluations.post("/{evaluation_id}/trials/{index}/reset")
async def reset_trial(
    project_id: UUID, evaluation_id: UUID, index: int, runner: EvaluationRunnerDep
) -> EvaluationTrial:
    """Back to pending, to run again. A running trial's episode is discarded; a saved one stays in the dataset."""
    return await runner.reset_trial(project_id, evaluation_id, index)
