"""The project's lineage tree, and setting a model's parent without making a cycle.

The tree is built from ``models.parent_model_id``. Each node carries its training data (dataset name, training
steps), the data mix of the episodes it was trained on (counted from their tags, never by reading frames or videos),
and its success in one selected evaluation: the tree never mixes scores from two runs.
"""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select, update

from db.schema import DatasetDB, JobDB, ModelDB, SnapshotDB
from exceptions import InvalidModelParentError, ResourceNotFoundError, ResourceType
from internal_datasets.episode_kinds import count_buckets
from schemas.model_lineage import DataMix, LineageEvaluation, LineageNode, LineageScore, ModelLineage
from services.evaluation_results import evaluation_results
from services.evaluation_service import EvaluationService
from services.model_import_service import IMPORT_JOB_MESSAGE
from settings import get_settings

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession

    from schemas.model import Model


def _never_recorded(root: Path) -> bool:
    """Whether nothing is there: the dataset folder, ``meta`` or ``meta/info.json`` is truly missing.

    Anything that is there but cannot be read is not "nothing recorded": a dangling or unreadable symlink, a folder
    it may not list, or a file where a folder should be. ``Path.exists`` would call those missing.
    """
    for path in (root, root / "meta", root / "meta" / "info.json"):
        try:
            found = path.lstat()
        except FileNotFoundError:
            return True
        except OSError:  # there, but not readable (permission denied, not a directory, ...)
            return False
        if stat.S_ISLNK(found.st_mode):
            try:
                path.stat()
            except OSError:  # a link to nothing, or to something it may not read
                return False
    return False


def data_mix(root: Path, source: str) -> DataMix | None:
    """Shares of the dataset at ``root`` by how its episodes were recorded.

    A linked dataset with nothing recorded yet (no ``meta/info.json``, often no folder at all) has no episodes: a
    mix of 0, which the lineage tells apart from a composition it cannot read (``None``: bad metadata or tags).
    """
    if source == "dataset" and _never_recorded(root):
        return DataMix(total=0, source="dataset")
    counts = count_buckets(root)
    if counts is None:
        return None
    return DataMix(total=sum(counts.values()), source=source, **counts)  # type: ignore[arg-type]


def _trained_here(job: JobDB | None) -> bool:
    """Whether a Studio training job made the model. ``models import-dir`` records a completed job too, which
    trained nothing (``IMPORT_JOB_MESSAGE``)."""
    return job is not None and job.message != IMPORT_JOB_MESSAGE


def _train_steps(job: JobDB | None) -> int | None:
    """The last step the job reported, else the steps it planned; ``None`` for an import or without either."""
    if job is None or not _trained_here(job):
        return None
    extra: Any = job.extra_info if isinstance(job.extra_info, dict) else {}
    payload: Any = job.payload if isinstance(job.payload, dict) else {}
    for value in (extra.get("global_step"), payload.get("max_steps")):
        try:
            if value is not None and int(value) > 0:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


class ModelLineageService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def lineage(self, project_id: UUID, evaluation_id: UUID | None) -> ModelLineage:
        """Every model of the project, scored from ``evaluation_id`` when given.

        Raises:
            ResourceNotFoundError: The project has no such evaluation.
        """
        evaluation = (
            await EvaluationService(self.session).get_evaluation(project_id, evaluation_id)
            if evaluation_id is not None
            else None
        )
        models = (await self.session.scalars(select(ModelDB).where(ModelDB.project_id == str(project_id)))).all()
        datasets = {
            row.id: row
            for row in (
                await self.session.scalars(select(DatasetDB).where(DatasetDB.project_id == str(project_id)))
            ).all()
        }
        job_ids = [model.train_job_id for model in models if model.train_job_id]
        jobs = (
            {job.id: job for job in (await self.session.scalars(select(JobDB).where(JobDB.id.in_(job_ids)))).all()}
            if job_ids
            else {}
        )
        snapshot_ids = [model.snapshot_id for model in models if model.snapshot_id]
        snapshots = (
            {
                row.id: row
                for row in (await self.session.scalars(select(SnapshotDB).where(SnapshotDB.id.in_(snapshot_ids)))).all()
            }
            if snapshot_ids
            else {}
        )

        def mix_source(model: ModelDB) -> tuple[Path, str] | None:
            snapshot = snapshots.get(model.snapshot_id) if model.snapshot_id else None
            if snapshot is not None and (Path(snapshot.path) / "meta" / "info.json").is_file():
                return Path(snapshot.path), "snapshot"
            if model.dataset_id:
                return get_settings().datasets_dir / model.dataset_id, "dataset"
            return None

        def mixes() -> dict[str, DataMix | None]:
            # Small JSON files only; several models trained on one dataset share one count.
            cache: dict[Path, DataMix | None] = {}
            result: dict[str, DataMix | None] = {}
            for model in models:
                found = mix_source(model)
                if found is None:
                    result[model.id] = None
                    continue
                root, source = found
                if root not in cache:
                    cache[root] = data_mix(root, source)
                result[model.id] = cache[root]
            return result

        by_model = await asyncio.to_thread(mixes)
        scores: dict[str, LineageScore] = {}
        summary: LineageEvaluation | None = None
        if evaluation is not None:
            for result in evaluation_results(evaluation).models:
                scores[str(result.model_id)] = LineageScore(
                    successes=result.successes,
                    n=result.n,
                    success_rate=result.success_rate,
                    planned=result.planned,
                    aborted=result.aborted,
                )
            summary = LineageEvaluation(
                id=evaluation.id,
                name=evaluation.name,
                status=evaluation.status,
                created_at=evaluation.created_at,
                model_ids=[model.model_id for model in evaluation.models],
            )
        nodes = [
            LineageNode(
                model_id=model.id,
                name=model.name,
                version=model.version,
                policy=model.policy,
                created_at=model.created_at,
                parent_model_id=model.parent_model_id,
                dataset_id=model.dataset_id,
                dataset_name=datasets[model.dataset_id].name if model.dataset_id in datasets else None,
                snapshot_id=model.snapshot_id,
                train_steps=_train_steps(jobs.get(model.train_job_id) if model.train_job_id else None),
                trained_in_studio=_trained_here(jobs.get(model.train_job_id) if model.train_job_id else None),
                data_mix=by_model.get(model.id),
                score=scores.get(model.id),
            )
            for model in models
        ]
        return ModelLineage(evaluation=summary, nodes=nodes)

    async def set_parent(self, model_id: UUID, parent_model_id: UUID | None) -> Model:
        """Make ``parent_model_id`` the model's parent, or clear it with ``None``.

        Raises:
            ResourceNotFoundError: No such model, or no such parent.
            InvalidModelParentError: The parent is the model itself, in another project, of another policy, or descends
                from the model.
        """
        from services.model_service import ModelService

        try:
            # Take SQLite's write lock before reading the chain, so two concurrent edits cannot each pass the cycle
            # check against the other's old state and together close a loop.
            locked = await self.session.execute(
                update(ModelDB).where(ModelDB.id == str(model_id)).values(id=ModelDB.id)
            )
            if locked.rowcount == 0:  # type: ignore[attr-defined]
                raise ResourceNotFoundError(ResourceType.MODEL, str(model_id))
            model = await self.session.get(ModelDB, str(model_id))
            if model is None:
                raise ResourceNotFoundError(ResourceType.MODEL, str(model_id))
            if parent_model_id is not None:
                await self._check_parent(model, str(parent_model_id))
            model.parent_model_id = str(parent_model_id) if parent_model_id is not None else None
            await self.session.commit()
        except Exception:
            await self.session.rollback()
            raise
        return await ModelService(self.session).get_model_by_id(model_id)

    async def _check_parent(self, model: ModelDB, parent_id: str) -> None:
        if parent_id == model.id:
            raise InvalidModelParentError("A model cannot be its own parent.")
        parent = await self.session.get(ModelDB, parent_id)
        if parent is None:
            raise ResourceNotFoundError(ResourceType.MODEL, parent_id)
        if parent.project_id != model.project_id:
            raise InvalidModelParentError(f"{parent.name!r} belongs to another project; pick a model of this project.")
        if parent.policy != model.policy:
            raise InvalidModelParentError(
                f"{parent.name!r} is a {parent.policy.upper()} model and {model.name!r} is {model.policy.upper()}: "
                "a model is fine-tuned only from a model of its own policy."
            )
        # Walk up from the parent: meeting the model means the parent descends from it.
        rows = (await self.session.execute(select(ModelDB.id, ModelDB.parent_model_id))).all()
        parents = {row.id: row.parent_model_id for row in rows}
        seen: set[str] = set()
        current: str | None = parent_id
        while current is not None and current not in seen:
            if current == model.id:
                raise InvalidModelParentError(
                    f"{parent.name!r} descends from {model.name!r}, so it cannot be its parent: "
                    "that would make a cycle."
                )
            seen.add(current)
            current = parents.get(current)
