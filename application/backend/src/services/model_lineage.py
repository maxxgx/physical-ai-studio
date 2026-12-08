"""The project's lineage tree, setting a model's parent without making a cycle, and confirming a model's base.

The tree is built from ``models.parent_model_id``. A model with no recorded parent whose policy only fine-tunes
from a pretrained checkpoint (``PRETRAINED_BASE_CHECKPOINTS``) descends from that base: an ``assumed`` link, which the
operator may confirm (``base_confirmed_at``). Confirming records descent with a gap, never a parent. Each node
carries its training data, the data mix of the episodes it was trained on, and its latest score on one scene set: the
latest evaluation on that set (by its origin id, kept when the set is deleted) that scored the model at least once.
"""

from __future__ import annotations

import asyncio
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select, update

from db.schema import DatasetDB, EvaluationDB, JobDB, ModelDB, SnapshotDB
from exceptions import EvaluationError, InvalidModelParentError, ResourceNotFoundError, ResourceType
from internal_datasets.episode_kinds import count_buckets
from repositories.mappers.evaluation_mapper import EvaluationMapper
from schemas.model_lineage import (
    Ancestry,
    BaseAncestry,
    DataMix,
    LineageBase,
    LineageNode,
    LineageSceneSet,
    LineageScore,
    ModelLineage,
    ParentAncestry,
    UnknownAncestry,
)
from services.model_import_service import IMPORT_JOB_MESSAGE
from settings import get_settings
from training.job import PRETRAINED_BASE_CHECKPOINTS

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession

    from schemas.evaluation import Evaluation, EvaluationTrial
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


def base_name(base_id: str) -> str:
    """``lerobot/pi05_base`` reads ``pi05 base``."""
    return base_id.rsplit("/", 1)[-1].replace("_", " ")


def ancestry(model: ModelDB) -> Ancestry:
    """A recorded parent; else the policy's pretrained base (a gap, confirmed or assumed); else unknown (a policy
    that trains from scratch)."""
    if model.parent_model_id:
        return ParentAncestry(parent_model_id=model.parent_model_id)  # type: ignore[arg-type]
    base_id = PRETRAINED_BASE_CHECKPOINTS.get(model.policy)
    if base_id is None:
        return UnknownAncestry()
    return BaseAncestry(
        base_id=base_id, confirmed=model.base_confirmed_at is not None, confirmed_at=model.base_confirmed_at
    )


def _when(evaluation: Evaluation) -> datetime:
    when = evaluation.started_at or evaluation.created_at or datetime.min.replace(tzinfo=UTC)
    return when if when.tzinfo is not None else when.replace(tzinfo=UTC)


def scene_sets(evaluations: list[Evaluation]) -> list[LineageSceneSet]:
    """The scene sets the evaluations ran, by origin id, latest first, named as the latest evaluation had it."""
    groups: dict[str, list[Evaluation]] = {}
    for evaluation in evaluations:
        if evaluation.scene_set_origin_id is not None:
            groups.setdefault(evaluation.scene_set_origin_id, []).append(evaluation)
    found = []
    for key, runs in groups.items():
        latest = max(runs, key=_when)
        found.append(
            LineageSceneSet(key=key, name=latest.scene_set_name, evaluations=len(runs), latest_at=_when(latest))
        )
    found.sort(key=lambda scene_set: scene_set.latest_at or datetime.min.replace(tzinfo=UTC), reverse=True)
    return found


def _scored(evaluation: Evaluation, model_id: str) -> list[EvaluationTrial]:
    return [t for t in evaluation.trials if str(t.model_id) == model_id and t.status == "scored"]


def latest_score(
    evaluations: list[Evaluation], scene_set: str, model_id: str, trained_on_set: bool
) -> LineageScore | None:
    """The model's score in the latest evaluation on ``scene_set`` that scored it at least once."""
    runs = [e for e in evaluations if e.scene_set_origin_id == scene_set and _scored(e, model_id)]
    if not runs:
        return None
    latest = max(runs, key=_when)
    scored = _scored(latest, model_id)
    planned = [t for t in latest.trials if str(t.model_id) == model_id and t.status != "skipped"]
    return LineageScore(
        evaluation_id=latest.id,
        evaluation_at=_when(latest),
        finished=latest.status == "finished",
        finished_early=latest.finished_early,
        successes=sum(t.result == "success" for t in scored),
        n=len(scored),
        planned=len(planned),
        trained_on_set=trained_on_set,
    )


class ModelLineageService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def lineage(self, project_id: UUID, scene_set: str | None) -> ModelLineage:
        """Every model of the project with its ancestry, the pretrained bases its nodes descend from, the scene sets
        the project's evaluations ran, and each model's latest score on ``scene_set`` (else the latest scored set)."""
        evaluations = [
            EvaluationMapper.from_schema(row)
            for row in (
                await self.session.scalars(select(EvaluationDB).where(EvaluationDB.project_id == str(project_id)))
            )
            .unique()
            .all()
        ]
        sets = scene_sets(evaluations)
        selected = scene_set
        if selected is None:
            scored = [s for s in sets if any(e.scene_set_origin_id == s.key and e.n_scored for e in evaluations)]
            selected = scored[0].key if scored else (sets[0].key if sets else None)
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

        def trained_on(model: ModelDB) -> bool:
            """Whether the model's training data is a recording of the selected scene set."""
            if selected is None:
                return False
            dataset_ids = {model.dataset_id}
            snapshot = snapshots.get(model.snapshot_id) if model.snapshot_id else None
            if snapshot is not None:
                dataset_ids.add(snapshot.dataset_id)
            for dataset_id in dataset_ids:
                dataset = datasets.get(dataset_id) if dataset_id else None
                origin = dataset.origin if dataset is not None and isinstance(dataset.origin, dict) else None
                if origin is not None and origin.get("scene_set_id") == selected:
                    return True
            return False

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
                ancestry=ancestry(model),
                score=latest_score(evaluations, selected, model.id, trained_on(model)) if selected else None,
            )
            for model in models
        ]
        used = {node.ancestry.base_id for node in nodes if isinstance(node.ancestry, BaseAncestry)}
        bases = [
            LineageBase(id=base_id, name=base_name(base_id), policy=policy)
            for policy, base_id in PRETRAINED_BASE_CHECKPOINTS.items()
            if base_id in used
        ]
        return ModelLineage(scene_sets=sets, selected_scene_set=selected, bases=bases, nodes=nodes)

    async def set_base(self, model_id: UUID, confirmed: bool) -> LineageNode:
        """Confirm (or undo) that a model with no recorded parent descends from its policy's base. Never a parent.

        Raises:
            ResourceNotFoundError: No such model.
            EvaluationError: ``has_parent`` (409); ``no_base_for_policy`` (400).
        """
        model = await self.session.get(ModelDB, str(model_id))
        if model is None:
            raise ResourceNotFoundError(ResourceType.MODEL, str(model_id))
        if model.parent_model_id is not None:
            raise EvaluationError(
                f"{model.name!r} has a recorded parent; clear it to confirm the base.", error_code="has_parent"
            )
        if model.policy not in PRETRAINED_BASE_CHECKPOINTS:
            raise EvaluationError(
                f"{model.policy.upper()} trains from scratch: it has no pretrained base.",
                error_code="no_base_for_policy",
                http_status=400,
            )
        model.base_confirmed_at = datetime.now(UTC) if confirmed else None
        await self.session.commit()
        lineage = await self.lineage(model.project_id, None)  # type: ignore[arg-type]
        return next(node for node in lineage.nodes if str(node.model_id) == str(model_id))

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
            if parent_model_id is not None:
                model.base_confirmed_at = None  # a recorded parent replaces the confirmed base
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
