"""Evaluation setup drafts, and Start: the recording and the evaluation made together, once per draft.

A draft is saved as typed under the id the client chose; ``problems`` says what Start would refuse. Start writes the
recording (a ``kind=evaluation`` dataset), the evaluation and the draft's ``submitted_evaluation_id`` in one
transaction: the repositories commit eagerly, so this writes ORM rows itself and commits once. The evaluation's
``draft_id`` is unique, so of two Starts of one draft only one inserts; the other returns the evaluation it made.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from db.schema import EvaluationDB, EvaluationDraftDB, ProjectEnvironmentDB
from exceptions import EvaluationError, ResourceNotFoundError, ResourceType
from repositories.mappers import DatasetMapper
from repositories.mappers.evaluation_mapper import EvaluationMapper
from runtime_session.model import export_supports_rtc
from schemas.dataset import Dataset, DatasetOrigin
from schemas.evaluation import (
    MAX_MODELS,
    TIMEOUT_LABEL,
    Evaluation,
    EvaluationModel,
    LabelWrite,
    Scene,
    normal_label_name,
)
from schemas.evaluation_draft import (
    DraftModel,
    DraftProblem,
    EvaluationDraft,
    EvaluationDraftBody,
    RunAgainDraft,
    SceneSetChange,
    SceneSetSource,
    SnapshotSource,
)
from services.evaluation_schedule import build_schedule
from services.evaluation_service import EvaluationService, evaluation_labels, now
from services.model_service import ModelService
from settings import get_settings

if TYPE_CHECKING:
    from datetime import datetime

    from sqlalchemy.ext.asyncio import AsyncSession

    from schemas.model import Model
    from schemas.runtime_session import ExecutionConfig


class _Scenes:
    """Where an evaluation's scenes come from: a scene set now, or an earlier evaluation as it ran."""

    def __init__(self, scenes: list[Scene], set_id: UUID | None, origin_id: str | None, name: str) -> None:
        self.scenes = scenes
        self.set_id = set_id
        self.origin_id = origin_id
        self.name = name


class _DraftTakenError(Exception):
    """Another Start consumed the draft while this one wrote."""


def _consumed(evaluation_id: str) -> EvaluationError:
    return EvaluationError(
        "This setup was started already and its evaluation was deleted; duplicate it for a new run.",
        error_code="draft_consumed",
        details={"submitted_evaluation_id": evaluation_id},
    )


def _require_acknowledged(row: EvaluationDraftDB, acknowledged: str | None) -> None:
    """Raises: EvaluationError: ``draft_changed`` (409): the draft's body is not the one the client acknowledged."""
    if acknowledged is not None and acknowledged != body_hash(row.body):
        raise EvaluationError(
            "This setup was changed since you last saw it (another tab?); review it, then start.",
            error_code="draft_changed",
            details={"body_hash": body_hash(row.body), "submitted_evaluation_id": row.submitted_evaluation_id},
        )


def body_hash(body: object) -> str:
    """A stable hash of a stored draft body (keys sorted), as clients acknowledge it."""
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _problem(field: str, code: str, message: str) -> DraftProblem:
    return DraftProblem(field=field, code=code, message=message)  # type: ignore[arg-type]


def _label_problems(labels: list[LabelWrite]) -> list[DraftProblem]:
    """Timeout as a name (it is added for you), and names or keys two labels share or a Studio hotkey has."""
    problems: list[DraftProblem] = []
    names: set[str] = set()
    keys: set[str] = set()
    bindings = get_settings().hotkeys.bindings
    for index, label in enumerate(labels):
        name = normal_label_name(label.name)
        if name == normal_label_name(TIMEOUT_LABEL):
            problems.append(_problem(f"labels[{index}].name", "label_name_reserved", "Timeout is added for you."))
        elif name in names:
            problems.append(_problem(f"labels[{index}].name", "label_name_duplicate", "Another label has this name."))
        names.add(name)
        if label.key is None:
            continue
        action = next((action for action, combo in bindings.items() if combo.lower() == label.key), None)
        if label.key in keys:
            problems.append(_problem(f"labels[{index}].key", "label_key_duplicate", "Another label has this key."))
        elif action is not None:
            problems.append(
                _problem(f"labels[{index}].key", "label_key_duplicate", f"{label.key.upper()} is Studio's {action}.")
            )
        keys.add(label.key)
    return problems


def _stamp(when: datetime) -> str:
    """``2026-12-08 09.14`` in the server's local time, as the prototype's Start named its dataset."""
    return when.astimezone().strftime("%Y-%m-%d %H.%M")


class EvaluationDraftService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def _row(self, project_id: UUID, draft_id: UUID) -> EvaluationDraftDB | None:
        row = await self.session.get(EvaluationDraftDB, str(draft_id), populate_existing=True)
        return row if row is not None and row.project_id == str(project_id) else None

    async def _draft(self, row: EvaluationDraftDB) -> EvaluationDraft:
        body = EvaluationDraftBody.model_validate(row.body)
        problems = [] if row.submitted_evaluation_id else await self.problems(UUID(row.project_id), body)
        return EvaluationDraft(
            id=UUID(row.id),
            project_id=UUID(row.project_id),
            body=body,
            submitted_evaluation_id=UUID(row.submitted_evaluation_id) if row.submitted_evaluation_id else None,
            body_hash=body_hash(row.body),
            problems=problems,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def get(self, project_id: UUID, draft_id: UUID) -> EvaluationDraft:
        """Raises: ResourceNotFoundError: no such draft in the project."""
        row = await self._row(project_id, draft_id)
        if row is None:
            raise ResourceNotFoundError(ResourceType.EVALUATION_DRAFT, draft_id)
        return await self._draft(row)

    async def save(self, project_id: UUID, draft_id: UUID, body: EvaluationDraftBody) -> EvaluationDraft:
        """Create or replace the draft.

        Raises:
            EvaluationError: The draft was started (``draft_submitted``): it is read-only.
            ResourceNotFoundError: The id is another project's draft.
        """
        row = await self.session.get(EvaluationDraftDB, str(draft_id), populate_existing=True)
        if row is not None and row.project_id != str(project_id):
            raise ResourceNotFoundError(ResourceType.EVALUATION_DRAFT, draft_id)
        if row is not None and row.submitted_evaluation_id:
            raise EvaluationError(
                "This setup was started; duplicate it to change it.",
                error_code="draft_submitted",
                details={"submitted_evaluation_id": row.submitted_evaluation_id},
            )
        stamp = now()
        if row is None:
            row = EvaluationDraftDB(
                id=str(draft_id),
                project_id=str(project_id),
                body=body.model_dump(mode="json"),
                created_at=stamp,
                updated_at=stamp,
            )
            self.session.add(row)
            await self.session.commit()
            return await self._draft(row)
        # Conditional in the write itself: a Start that consumed the draft meanwhile wins, and this save changes
        # nothing (the body it started stays the draft's body).
        saved = await self.session.execute(
            update(EvaluationDraftDB)
            .where(EvaluationDraftDB.id == str(draft_id), EvaluationDraftDB.submitted_evaluation_id.is_(None))
            .values(body=body.model_dump(mode="json"), updated_at=stamp)
            .execution_options(synchronize_session=False)
        )
        await self.session.commit()
        fresh = await self._row(project_id, draft_id)
        if saved.rowcount != 1 or fresh is None:  # type: ignore[attr-defined]
            raise EvaluationError(
                "This setup was started; duplicate it to change it.",
                error_code="draft_submitted",
                details={"submitted_evaluation_id": fresh.submitted_evaluation_id if fresh else None},
            )
        return await self._draft(fresh)

    # What Start checks

    async def _models(self, project_id: UUID, models: list[DraftModel]) -> dict[UUID, Model]:
        service = ModelService(self.session)
        found: dict[UUID, Model] = {}
        for entry in models:
            try:
                model = await service.get_model_by_id(entry.model_id)
            except ResourceNotFoundError:
                continue
            if model.project_id == project_id:
                found[entry.model_id] = model
        return found

    async def _scenes(self, project_id: UUID, body: EvaluationDraftBody) -> _Scenes | None:
        evaluations = EvaluationService(self.session)
        if isinstance(body.scenes, SceneSetSource):
            try:
                scene_set = await evaluations.get_scene_set(project_id, body.scenes.scene_set_id)
            except ResourceNotFoundError:
                return None
            return _Scenes(scene_set.scenes, scene_set.id, str(scene_set.id), scene_set.name)
        if isinstance(body.scenes, SnapshotSource):
            try:
                source = await evaluations.get_evaluation(project_id, body.scenes.evaluation_id)
            except ResourceNotFoundError:
                return None
            return _Scenes(source.scenes, source.scene_set_id, source.scene_set_origin_id, source.scene_set_name)
        return None

    async def problems(self, project_id: UUID, body: EvaluationDraftBody) -> list[DraftProblem]:
        """What Start would refuse, beside the field it is about."""
        return [
            *await self._model_problems(project_id, body.models, default_execution=body.control.execution),
            *await self._scene_problems(project_id, body),
            *await self._environment_problems(project_id, body.environment_id),
            *_label_problems(body.labels),
        ]

    async def _model_problems(
        self,
        project_id: UUID,
        models: list[DraftModel],
        *,
        default_execution: ExecutionConfig | None = None,
    ) -> list[DraftProblem]:
        problems: list[DraftProblem] = []
        if not models:
            problems.append(_problem("models", "no_models", "Pick a model to evaluate."))
        elif len(models) > MAX_MODELS:
            problems.append(
                _problem("models", "too_many_models", f"An evaluation compares at most {MAX_MODELS} models.")
            )
        found = await self._models(project_id, models)
        seen: set[UUID] = set()
        for index, entry in enumerate(models):
            field = f"models[{index}]"
            model = found.get(entry.model_id)
            effective_exec = entry.execution or default_execution
            effective_mode = effective_exec.mode if effective_exec is not None else "sync"
            if entry.model_id in seen:
                problems.append(_problem(field, "duplicate_model", "This model is already picked."))
            elif model is None:
                problems.append(_problem(field, "model_not_found", "This model is not in the project."))
            elif entry.backend not in model.available_backends:
                problems.append(
                    _problem(
                        field,
                        "model_export_missing",
                        f"{model.name} has no {entry.backend} export "
                        f"(it has: {', '.join(model.available_backends) or 'none'}).",
                    )
                )
            elif effective_mode == "rtc" and not export_supports_rtc(
                ModelService.resolve_export(model, entry.backend, entry.variant)
            ):
                problems.append(
                    _problem(
                        field,
                        "model_not_rtc",
                        f"{model.name} ({entry.backend}) was exported without RTC inputs; override this model to "
                        "Synchronous or Asynchronous, or pick an RTC export.",
                    )
                )
            seen.add(entry.model_id)
        return problems

    async def _scene_problems(self, project_id: UUID, body: EvaluationDraftBody) -> list[DraftProblem]:
        if body.scenes is None:
            return [_problem("scenes", "no_scenes", "Pick a scene set.")]
        scenes = await self._scenes(project_id, body)
        if scenes is None:
            return [_problem("scenes", "scene_set_not_found", "That scene set is gone; pick another.")]
        if not scenes.scenes:
            return [_problem("scenes", "no_scenes", f"{scenes.name or 'The scene set'} has no scenes.")]
        return []

    async def _environment_problems(self, project_id: UUID, environment_id: UUID | None) -> list[DraftProblem]:
        if environment_id is None:
            return [_problem("environment_id", "no_environment", "Pick the robot.")]
        found = await self.session.scalar(
            select(ProjectEnvironmentDB.id).where(
                ProjectEnvironmentDB.id == str(environment_id), ProjectEnvironmentDB.project_id == str(project_id)
            )
        )
        if found is None:
            return [_problem("environment_id", "environment_not_found", "That robot is not in the project.")]
        return []

    # Start

    async def _started(self, project_id: UUID, draft_id: UUID) -> Evaluation | None:
        evaluation_id = await self.session.scalar(
            select(EvaluationDB.id).where(
                EvaluationDB.draft_id == str(draft_id), EvaluationDB.project_id == str(project_id)
            )
        )
        if evaluation_id is None:
            return None
        return await EvaluationService(self.session).get_evaluation(project_id, UUID(evaluation_id))

    async def _require_started_with(self, draft_id: UUID, row: EvaluationDraftDB, acknowledged: str | None) -> None:
        """A repeated Start is the started evaluation only with the hash that evaluation was started from.

        Raises:
            EvaluationError: ``draft_changed`` (409).
        """
        consumed = await self.session.scalar(
            select(EvaluationDB.draft_hash).where(EvaluationDB.draft_id == str(draft_id))
        )
        expected = consumed or body_hash(row.body)  # an evaluation from before the hash was kept: the read-only body
        if acknowledged is not None and acknowledged != expected:
            raise EvaluationError(
                "This setup was started with other settings than the ones you saw (another tab?); open that run "
                "or review the setup.",
                error_code="draft_changed",
                details={"body_hash": expected, "submitted_evaluation_id": row.submitted_evaluation_id},
            )

    async def start(self, project_id: UUID, draft_id: UUID, acknowledged: str | None = None) -> tuple[Evaluation, bool]:
        """Make the draft's recording and evaluation, in one transaction; the evaluation already made if any.

        Returns:
            The evaluation, and whether this call made it.

        Raises:
            ResourceNotFoundError: No such draft in the project.
            EvaluationError: ``start_refused`` (400) with ``problems``.
        """
        row = await self._row(project_id, draft_id)
        if row is None:
            raise ResourceNotFoundError(ResourceType.EVALUATION_DRAFT, draft_id)
        # A consumed draft's body is the body it started (a submitted draft is read-only, and it is consumed only if
        # unchanged since it was checked): every success, the idempotent one too, is for the acknowledged body only.
        if (started := await self._started(project_id, draft_id)) is not None:
            await self._require_started_with(draft_id, row, acknowledged)
            return started, False
        _require_acknowledged(row, acknowledged)
        if row.submitted_evaluation_id:
            raise _consumed(row.submitted_evaluation_id)
        seen_at = row.updated_at
        body = EvaluationDraftBody.model_validate(row.body)
        problems = await self.problems(project_id, body)
        if problems:
            raise EvaluationError(
                "; ".join(problem.message for problem in problems),
                error_code="start_refused",
                http_status=400,
                details={"problems": [problem.model_dump(mode="json") for problem in problems]},
            )
        found = await self._models(project_id, body.models)
        scenes = await self._scenes(project_id, body)
        assert scenes is not None and body.environment_id is not None  # noqa: S101 - no problems

        stamp = now()
        label = _stamp(stamp)
        evaluation_id = uuid4()
        dataset = Dataset(
            id=uuid4(),
            name=f"Eval · {scenes.name} · {label}",
            default_task=scenes.scenes[0].prompt,
            project_id=project_id,
            environment_id=body.environment_id,
            kind="evaluation",
            origin=DatasetOrigin(
                evaluation_id=evaluation_id,
                evaluation_started_at=stamp,
                scene_set_id=scenes.origin_id,
                scene_set_name=scenes.name or None,
            ),
        )
        models = [
            EvaluationModel(
                model_id=entry.model_id,
                backend=entry.backend,
                variant=entry.variant,
                device=entry.device or body.device,
                name=found[entry.model_id].name,
                execution=entry.execution,
            )
            for entry in body.models
        ]
        evaluation = Evaluation(
            id=evaluation_id,
            project_id=project_id,
            name=f"{label} · {scenes.name}" if scenes.name else label,
            scene_set_id=scenes.set_id,
            scene_set_origin_id=scenes.origin_id,
            scene_set_name=scenes.name,
            scenes=scenes.scenes,
            models=models,
            trials_per_scene=body.trials_per_scene,
            order=body.order,
            time_limit_s=body.time_limit_s,
            labels=evaluation_labels(body.labels),
            control=body.control,
            after_trial="hold",
            environment_id=body.environment_id,
            dataset_id=dataset.id,
            operator="",
            notes=body.notes,
            status="planned",
            created_at=stamp,
            draft_id=draft_id,
            clone_of=body.clone_of,
            trials=build_schedule(
                scenes.scenes, [model.model_id for model in models], body.trials_per_scene, body.order
            ),
        )
        try:
            self.session.add(DatasetMapper.to_schema(dataset))
            await self.session.flush()
            evaluation_row = EvaluationMapper.to_schema(evaluation)
            evaluation_row.draft_hash = body_hash(row.body)  # the body checked above, consumed below only if unchanged
            self.session.add(evaluation_row)
            await self.session.flush()
            # Consumed once and for good: only a draft no Start has consumed takes this evaluation.
            consumed = await self.session.execute(
                update(EvaluationDraftDB)
                .where(
                    EvaluationDraftDB.id == str(draft_id),
                    EvaluationDraftDB.submitted_evaluation_id.is_(None),
                    EvaluationDraftDB.updated_at == seen_at,  # the body checked is the body started
                )
                .values(submitted_evaluation_id=str(evaluation_id), updated_at=stamp)
                .execution_options(synchronize_session=False)
            )
            if consumed.rowcount != 1:  # type: ignore[attr-defined]
                raise _DraftTakenError
            await self.session.commit()
        except (IntegrityError, _DraftTakenError):
            # Another Start of this draft got there first.
            await self.session.rollback()
            fresh = await self._row(project_id, draft_id)
            if (started := await self._started(project_id, draft_id)) is not None and fresh is not None:
                await self._require_started_with(draft_id, fresh, acknowledged)  # the winner may have another body
                return started, False
            if fresh is not None and fresh.submitted_evaluation_id:
                raise _consumed(fresh.submitted_evaluation_id) from None
            raise
        except Exception:
            await self.session.rollback()
            raise
        return await EvaluationService(self.session).get_evaluation(project_id, evaluation_id), True

    # Run again

    async def run_again(
        self, project_id: UUID, evaluation_id: UUID, *, clear_clone_of: bool = False
    ) -> RunAgainDraft:
        """A new draft cloning the evaluation: its scenes as run, models with their format and device, robot,
        schedule, time limit, labels and control.

        When ``clear_clone_of`` is True (used by ``reset_to_draft`` before deleting the source evaluation), the draft
        points to the live ``SceneSetSource`` when the set still exists (since the snapshot evaluation is being
        removed) and leaves ``clone_of`` as ``None``.

        Raises:
            ResourceNotFoundError: No such evaluation in the project.
        """
        source = await EvaluationService(self.session).get_evaluation(project_id, evaluation_id)
        devices = {model.device for model in source.models}
        device = devices.pop() if len(devices) == 1 else "auto"
        set_change = await self._set_change(project_id, source)
        scene_source: SceneSetSource | SnapshotSource | None
        if clear_clone_of:
            origin_id = source.scene_set_origin_id or (str(source.scene_set_id) if source.scene_set_id else None)
            scene_source = (
                SceneSetSource(scene_set_id=UUID(origin_id)) if origin_id and set_change.now is not None else None
            )
        else:
            scene_source = SnapshotSource(evaluation_id=source.id)
        body = EvaluationDraftBody(
            models=[
                DraftModel(
                    model_id=model.model_id,
                    backend=model.backend,
                    variant=model.variant,
                    device=None if model.device == device else model.device,
                    execution=None if model.execution == source.control.execution else model.execution,
                )
                for model in source.models
            ],
            device=device,
            scenes=scene_source,
            environment_id=source.environment_id,
            trials_per_scene=source.trials_per_scene,
            order=source.order,
            time_limit_s=source.time_limit_s,
            labels=[
                LabelWrite(name=label.name, color=label.color, key=label.key)
                for label in source.labels
                if label.builtin != "timeout"
            ],
            control=source.control,
            clone_of=None if clear_clone_of else source.id,
        )
        draft = await self.save(project_id, uuid4(), body)
        return RunAgainDraft(**draft.model_dump(), scene_set=set_change)

    async def _set_change(self, project_id: UUID, source: Evaluation) -> SceneSetChange:
        """The set as it is now against the scenes the evaluation ran; any difference (a pose too) is a change."""
        now_scenes: list[Scene] | None = None
        if source.scene_set_origin_id is not None:
            try:
                scene_set = await EvaluationService(self.session).get_scene_set(
                    project_id, UUID(source.scene_set_origin_id)
                )
                now_scenes = scene_set.scenes
            except (ResourceNotFoundError, ValueError):
                now_scenes = None
        as_run = [scene.model_dump(mode="json") for scene in source.scenes]
        now_dump = [scene.model_dump(mode="json") for scene in now_scenes] if now_scenes is not None else None
        return SceneSetChange(
            changed=now_dump != as_run,
            as_run=len(source.scenes),
            now=len(now_scenes) if now_scenes is not None else None,
        )
