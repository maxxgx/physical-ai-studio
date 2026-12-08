"""Evaluation recordings: the datasets evaluations record into (``kind=evaluation``), kept apart from training data.

A recording is read-only: its episodes are what the evaluation's trials point at. It is kept when its evaluation is
deleted (``origin.evaluation_deleted``); deleting it is refused until an ownership check exists.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import select

from db.schema import DatasetDB, EvaluationDB
from exceptions import BaseException as StudioError
from repositories.mappers import DatasetMapper
from schemas.dataset import Dataset, DatasetOrigin, EvaluationRecording, EvaluationRecordingStatus
from settings import get_settings

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession


class DatasetReadOnlyError(StudioError):
    """A write to an evaluation's recordings, which only their evaluation records into."""

    def __init__(self, dataset: Dataset, *, error_code: str = "dataset_read_only") -> None:
        if error_code == "recordings_kept":
            message = f"{dataset.name!r} holds an evaluation's recordings; they are kept."
        else:
            message = f"{dataset.name!r} holds an evaluation's recordings, which are read-only."
        super().__init__(message=message, error_code=error_code, http_status=409)


def check_writable(dataset: Dataset) -> None:
    """Refuse changing episodes or the name of a dataset that is not training data.

    Raises:
        DatasetReadOnlyError: ``dataset_read_only``.
    """
    if dataset.read_only:
        raise DatasetReadOnlyError(dataset)


def check_deletable(dataset: Dataset) -> None:
    """Refuse deleting an evaluation's recordings: nothing checks yet what else uses them.

    Raises:
        DatasetReadOnlyError: ``recordings_kept``.
    """
    if dataset.kind == "evaluation":
        raise DatasetReadOnlyError(dataset, error_code="recordings_kept")


def _folder_size(root: Path) -> int:
    total = 0
    for folder, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += (Path(folder) / name).lstat().st_size
            except OSError:
                continue
    return total


def _episodes(root: Path) -> int:
    try:
        info = json.loads((root / "meta" / "info.json").read_text())
    except (OSError, ValueError):
        return 0
    return int(info.get("total_episodes", 0)) if isinstance(info, dict) else 0


def _status(origin: DatasetOrigin | None, existing: set[str]) -> EvaluationRecordingStatus:
    if origin is None:
        return "unlinked"
    if origin.evaluation_deleted or str(origin.evaluation_id) not in existing:
        return "from_deleted"
    return "linked"


def _when(row: DatasetDB, origin: DatasetOrigin | None) -> datetime:
    when = origin.evaluation_started_at if origin is not None else None
    when = when or row.created_at or datetime.min
    return when if when.tzinfo is not None else when.replace(tzinfo=UTC)


class EvaluationRecordingService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list(self, project_id: UUID) -> list[EvaluationRecording]:
        """The project's evaluation recordings, newest first, with episodes and bytes on disk."""
        rows = (
            await self.session.scalars(
                select(DatasetDB).where(DatasetDB.project_id == str(project_id), DatasetDB.kind == "evaluation")
            )
        ).all()
        existing = set(
            (await self.session.scalars(select(EvaluationDB.id).where(EvaluationDB.project_id == str(project_id))))
            .unique()
            .all()
        )
        datasets = [DatasetMapper.from_schema(row) for row in rows]
        roots = [get_settings().datasets_dir / str(dataset.id) for dataset in datasets]

        def measure() -> list[tuple[int, int]]:
            return [(_episodes(root), _folder_size(root)) for root in roots]

        sizes = await asyncio.to_thread(measure)
        recordings = [
            (
                _when(row, dataset.origin),
                EvaluationRecording(
                    dataset=dataset,
                    episodes=episodes,
                    size_bytes=size,
                    status=_status(dataset.origin, existing),
                    evaluation_id=dataset.origin.evaluation_id if dataset.origin is not None else None,
                ),
            )
            for row, dataset, (episodes, size) in zip(rows, datasets, sizes, strict=True)
        ]
        recordings.sort(key=lambda pair: pair[0], reverse=True)
        return [recording for _, recording in recordings]

    async def keep_for_deleted(self, evaluation_id: UUID) -> None:
        """Mark the recordings of an evaluation being deleted as kept: ``origin.evaluation_deleted``. No commit."""
        rows = (await self.session.scalars(select(DatasetDB).where(DatasetDB.kind == "evaluation"))).all()
        for row in rows:
            if isinstance(row.origin, dict) and row.origin.get("evaluation_id") == str(evaluation_id):
                row.origin = {**row.origin, "evaluation_deleted": True}
