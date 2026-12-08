from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from lerobot.datasets.io_utils import load_tasks

from api.dependencies import AsyncSessionDep, get_model_service, get_project_service, get_project_thumbnail_service
from schemas import EvaluationRecording, Model, Project
from schemas.model_lineage import ModelLineage
from services import ModelService, ProjectService, ProjectThumbnailService
from services.evaluation_recordings import EvaluationRecordingService
from services.model_lineage import ModelLineageService

router = APIRouter(prefix="/api/projects", tags=["Projects"])


@router.get("")
async def list_projects(
    project_service: Annotated[ProjectService, Depends(get_project_service)],
) -> list[Project]:
    """Fetch all projects."""
    return await project_service.get_project_list()


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_project(
    project: Project,
    project_service: Annotated[ProjectService, Depends(get_project_service)],
) -> Project:
    """Create a new project."""
    return await project_service.create_project(project)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: UUID,
    project_service: Annotated[ProjectService, Depends(get_project_service)],
) -> None:
    """Delete a project."""
    await project_service.delete_project(project_id)


@router.get("/{project_id}")
async def get_project(
    project_id: UUID,
    project_service: Annotated[ProjectService, Depends(get_project_service)],
) -> Project:
    """Get project by id."""
    return await project_service.get_project_by_id(project_id)


@router.get("/{project_id}/models")
async def get_project_models(
    project_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
) -> list[Model]:
    """Get all models of a project."""
    return await model_service.get_project_models(project_id)


@router.get("/{project_id}/models/lineage")
async def get_project_model_lineage(
    project_id: UUID,
    session: AsyncSessionDep,
    scene_set: Annotated[
        str | None,
        Query(description="A scene set's origin id (``scene_sets[].key``); left out, the latest scored set"),
    ] = None,
) -> ModelLineage:
    """Every model of the project with its ancestry, training data and data mix, and pretrained bases.

    A node's score is its latest evaluation on the selected scene set with at least one scored trial.
    """
    return await ModelLineageService(session).lineage(project_id, scene_set)


@router.get("/{project_id}/evaluation-recordings")
async def list_evaluation_recordings(project_id: UUID, session: AsyncSessionDep) -> list[EvaluationRecording]:
    """The project's evaluation recordings (``kind=evaluation`` datasets), newest first: one row per dataset."""
    return await EvaluationRecordingService(session).list(project_id)


@router.get("/{project_id}/tasks")
async def get_tasks_for_dataset(
    project_id: UUID,
    project_service: Annotated[ProjectService, Depends(get_project_service)],
) -> dict[str, list[str]]:
    """Get all dataset tasks of a project."""
    project = await project_service.get_project_by_id(project_id)
    res = {}

    for dataset in project.datasets:
        path = Path(dataset.path)
        res[dataset.name] = list(load_tasks(path).index) if (path / "meta/info.json").is_file() else []

    return res


@router.get("/{project_id}/thumbnail")
async def get_project_thumbnail(
    project_id: UUID,
    project_service: Annotated[ProjectService, Depends(get_project_service)],
    project_thumbnail_service: Annotated[ProjectThumbnailService, Depends(get_project_thumbnail_service)],
    width: Annotated[int, Query(ge=32, le=1920)] = 156,
    height: Annotated[int, Query(ge=32, le=1080)] = 156,
) -> Response:
    """Get a project thumbnail from the first frame of the first episode in the first dataset."""
    project = await project_service.get_project_by_id(project_id)
    thumbnail = project_thumbnail_service.get_thumbnail(project=project, width=width, height=height)

    if thumbnail is None:
        return Response(status_code=status.HTTP_404_NOT_FOUND)

    cache_headers = {
        "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
        "Last-Modified": thumbnail.last_modified,
    }

    return Response(content=thumbnail.content, media_type="image/png", headers=cache_headers)
