"""Scene sets, evaluations and the state of their trials, in the database; scene photos on disk.

Nothing here touches a runtime session: ``services/evaluation_runner.py`` runs trials and calls the trial
transitions below (``trial_started``, ``trial_stopped``, ...) as the session does its part.
"""

from __future__ import annotations

import io
import os
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from db.schema import DatasetDB, ModelDB, ProjectEnvironmentDB, SnapshotDB
from exceptions import EvaluationError, ResourceNotFoundError, ResourceType
from repositories.evaluation_repo import EvaluationRepository, SceneSetRepository, TrialWrite
from schemas.evaluation import (
    INTERRUPTED_BY,
    LABEL_COLORS,
    MAX_LABELS,
    TIMEOUT_LABEL,
    Evaluation,
    EvaluationCreate,
    EvaluationLabel,
    EvaluationModel,
    EvaluationResults,
    EvaluationSummary,
    EvaluationTrial,
    EvaluationUpdate,
    LabelColor,
    LabelSuggestion,
    LabelUpdate,
    LabelWrite,
    PoseOffset,
    Scene,
    SceneSet,
    SceneSetWrite,
    SceneStart,
    TrialAnnotation,
    TrialEndedBy,
    TrialRuntime,
    TrialScore,
    derive_multi_eval_result,
    normal_label_name,
    normalize_item_outcomes,
    trial_target_count,
)
from services.evaluation_recordings import EvaluationRecordingService
from services.evaluation_results import evaluation_results
from services.evaluation_schedule import build_schedule
from settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from services.dataset_service import DatasetService
    from services.model_service import ModelService

MAX_PHOTO_BYTES = 10 * 1024 * 1024
_PHOTO_FORMATS = {"JPEG": "jpg", "PNG": "png"}
DRAFT_PHOTO_KEEP_S = 24 * 3600
"""How long a photo no scene shows is kept: the editor takes photos before its scene set is saved."""


def now() -> datetime:
    """The time trials and evaluations are stamped with."""
    return datetime.now(UTC)


def scene_photo_dir(project_id: UUID) -> Path:
    """Where the project's scene photos are stored, each under a new name."""
    return get_settings().storage_dir / "scene_photos" / str(project_id)


class EvaluationService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    def _scene_sets(self, project_id: UUID) -> SceneSetRepository:
        return SceneSetRepository(self.session, project_id)

    def _evaluations(self, project_id: UUID) -> EvaluationRepository:
        return EvaluationRepository(self.session, project_id)

    # Scene sets

    async def list_scene_sets(self, project_id: UUID) -> list[SceneSet]:
        return await self._scene_sets(project_id).get_all()

    async def get_scene_set(self, project_id: UUID, scene_set_id: UUID) -> SceneSet:
        scene_set = await self._scene_sets(project_id).get_by_id(scene_set_id)
        if scene_set is None:
            raise ResourceNotFoundError(ResourceType.SCENE_SET, scene_set_id)
        return scene_set

    async def create_scene_set(self, project_id: UUID, write: SceneSetWrite) -> SceneSet:
        """Store a new scene set; a scene's photo, if sent, must be a photo the project stores (a draft photo).

        Raises:
            EvaluationError: A scene's photo is not stored in the project (400).
        """
        scenes = _named([_with_stored_photo(project_id, scene, None) for scene in write.scenes])
        stamp = now()
        scene_set = SceneSet(
            id=uuid4(), project_id=project_id, name=write.name, scenes=scenes, created_at=stamp, updated_at=stamp
        )
        await self._scene_sets(project_id).save(scene_set)
        return await self.get_scene_set(project_id, scene_set.id)

    async def update_scene_set(self, project_id: UUID, scene_set_id: UUID, write: SceneSetWrite) -> SceneSet:
        """Replace the name and scenes; a scene sent without a photo or start keeps those stored for its id.

        Raises:
            EvaluationError: A scene's photo is not stored in the project (400).
        """
        existing = await self.get_scene_set(project_id, scene_set_id)
        stored = {scene.id: scene for scene in existing.scenes}
        scenes = _named([_with_stored_photo(project_id, scene, stored.get(scene.id)) for scene in write.scenes])
        await self._save_scenes(project_id, existing, scenes, name=write.name)
        await self._collect_photos(project_id, released=_photos(existing.scenes))
        return await self.get_scene_set(project_id, scene_set_id)

    async def _save_scenes(self, project_id: UUID, scene_set: SceneSet, scenes: list[Scene], name: str) -> None:
        await self._scene_sets(project_id).replace(
            scene_set.model_copy(update={"name": name, "scenes": scenes, "updated_at": now()})
        )

    async def delete_scene_set(self, project_id: UUID, scene_set_id: UUID) -> None:
        existing = await self.get_scene_set(project_id, scene_set_id)
        await self._scene_sets(project_id).delete_by_id(scene_set_id)
        await self._collect_photos(project_id, released=_photos(existing.scenes))

    # Scene photos

    async def set_scene_photo(
        self,
        project_id: UUID,
        scene_set_id: UUID,
        scene_id: str,
        image: bytes,
        start: SceneStart | None = None,
        camera: str | None = None,
        camera_photos: dict[str, str] | None = None,
    ) -> SceneSet:
        """Store ``image`` (JPEG or PNG) as the scene's photo, replacing the one it had, and ``start`` if given.

        ``camera`` is the session camera it was taken with (``None`` for an upload): the photo's ``photo_camera``.
        ``camera_photos`` are the other cameras' frames taken with it, already stored (``store_draft_photo``).

        Raises:
            EvaluationError: Not a JPEG or PNG image, or too big (400).
        """
        scene_set = await self.get_scene_set(project_id, scene_set_id)
        scene = _scene(scene_set, scene_id)
        photo = _store_photo(project_id, image)
        frames = None if camera is None else {**(camera_photos or {}), camera: photo}
        update: dict[str, object] = {"photo": photo, "photo_camera": camera, "camera_photos": frames}
        if start is not None:
            update["start"] = start
        scenes = [s.model_copy(update=update) if s.id == scene.id else s for s in scene_set.scenes]
        await self._save_scenes(project_id, scene_set, scenes, name=scene_set.name)
        await self._collect_photos(project_id, released=_photos(scene_set.scenes))
        return await self.get_scene_set(project_id, scene_set_id)

    async def set_scene_start(self, project_id: UUID, scene_set_id: UUID, scene_id: str, start: SceneStart) -> SceneSet:
        """Replace only the scene's start (Replace with current pose); its photo stays."""
        scene_set = await self.get_scene_set(project_id, scene_set_id)
        scene = _scene(scene_set, scene_id)
        scenes = [s.model_copy(update={"start": start}) if s.id == scene.id else s for s in scene_set.scenes]
        await self._save_scenes(project_id, scene_set, scenes, name=scene_set.name)
        return await self.get_scene_set(project_id, scene_set_id)

    async def clear_scene_photo(self, project_id: UUID, scene_set_id: UUID, scene_id: str) -> SceneSet:
        scene_set = await self.get_scene_set(project_id, scene_set_id)
        scene = _scene(scene_set, scene_id)
        scenes = [
            s.model_copy(update={"photo": None, "photo_camera": None, "camera_photos": None}) if s.id == scene.id else s
            for s in scene_set.scenes
        ]
        await self._save_scenes(project_id, scene_set, scenes, name=scene_set.name)
        await self._collect_photos(project_id, released=_photos(scene_set.scenes))
        return await self.get_scene_set(project_id, scene_set_id)

    @staticmethod
    def store_draft_photo(project_id: UUID, image: bytes) -> str:
        """Store a photo no scene shows yet (the editor's draft); it is kept for a day unless a scene takes it.

        Raises:
            EvaluationError: Not a JPEG or PNG image, or too big (400).
        """
        return _store_photo(project_id, image)

    @staticmethod
    def photo_path(project_id: UUID, photo: str) -> Path:
        """The stored photo's file.

        Raises:
            ResourceNotFoundError: No such photo in the project.
        """
        if not _is_photo_id(photo):
            raise ResourceNotFoundError(ResourceType.SCENE_PHOTO, photo)
        path = scene_photo_dir(project_id) / photo
        if not path.is_file():
            raise ResourceNotFoundError(ResourceType.SCENE_PHOTO, photo)
        return path

    async def _collect_photos(self, project_id: UUID, *, released: set[str]) -> None:
        """Remove the project's photos no scene set or evaluation shows any more.

        An evaluation keeps the scenes it was created with, so a photo replaced in the scene set stays as long as
        an evaluation shows it. A photo no scene ever showed (a draft) is kept for ``DRAFT_PHOTO_KEEP_S``; one that
        a scene showed until this change (``released``) goes at once.
        """
        directory = scene_photo_dir(project_id)
        if not directory.is_dir():
            return
        used = _photos([scene for scene_set in await self.list_scene_sets(project_id) for scene in scene_set.scenes])
        used |= _photos(
            [scene for evaluation in await self._evaluations(project_id).get_all() for scene in evaluation.scenes]
        )
        drafts_from = time.time() - DRAFT_PHOTO_KEEP_S
        for path in directory.iterdir():
            if (
                path.name not in used
                and _is_photo_id(path.name)
                and (path.name in released or path.stat().st_mtime < drafts_from)
            ):
                path.unlink(missing_ok=True)

    # Evaluations

    async def list_evaluations(self, project_id: UUID) -> list[EvaluationSummary]:
        evaluations = await self._evaluations(project_id).get_all()
        return [
            EvaluationSummary.model_validate(evaluation.model_dump(exclude={"trials", "current_trial", "next_trial"}))
            for evaluation in evaluations
        ]

    async def get_evaluation(self, project_id: UUID, evaluation_id: UUID) -> Evaluation:
        evaluation = await self._evaluations(project_id).get_by_id(evaluation_id)
        if evaluation is None:
            raise ResourceNotFoundError(ResourceType.EVALUATION, evaluation_id)
        return evaluation

    async def create_evaluation(
        self,
        project_id: UUID,
        create: EvaluationCreate,
        models: ModelService,
        datasets: DatasetService,
    ) -> Evaluation:
        """Check what the evaluation names, and fix its schedule.

        Raises:
            ResourceNotFoundError: The scene set, a model, the dataset or the environment is not in the project.
            EvaluationError: The scene set has no scenes, or a model has no such export (400).
        """
        scene_set = await self.get_scene_set(project_id, create.scene_set_id)
        if not scene_set.scenes:
            raise EvaluationError(
                f"Scene set {scene_set.name!r} has no scenes.", error_code="no_scenes", http_status=400
            )
        named: list[EvaluationModel] = []
        for entry in create.models:
            model = await models.get_model_by_id(entry.model_id)
            if model.project_id != project_id:
                raise ResourceNotFoundError(ResourceType.MODEL, entry.model_id)
            if entry.backend not in model.available_backends:
                raise EvaluationError(
                    f"Model {model.name!r} has no {entry.backend!r} export "
                    f"(it has: {', '.join(model.available_backends) or 'none'}).",
                    error_code="model_export_missing",
                    http_status=400,
                )
            named.append(entry.model_copy(update={"name": model.name}))
        dataset = await datasets.get_dataset_by_id(create.dataset_id)
        if dataset.project_id != project_id:
            raise ResourceNotFoundError(ResourceType.DATASET, create.dataset_id)
        if create.environment_id is not None and not await self._environment_exists(project_id, create.environment_id):
            raise ResourceNotFoundError(ResourceType.ENVIRONMENT, create.environment_id)
        labels = evaluation_labels(create.labels)
        if len(labels) > MAX_LABELS:
            raise EvaluationError(
                f"An evaluation has at most {MAX_LABELS} labels, Timeout included.",
                error_code="too_many_labels",
                http_status=400,
            )
        check_hotkey_conflicts([label.key for label in labels])

        evaluation = Evaluation(
            id=uuid4(),
            project_id=project_id,
            name=create.name,
            scene_set_id=scene_set.id,
            scene_set_origin_id=str(scene_set.id),
            scene_set_name=scene_set.name,
            scenes=scene_set.scenes,
            models=named,
            trials_per_scene=create.trials_per_scene,
            order=create.order,
            time_limit_s=create.time_limit_s,
            labels=labels,
            control=create.control,
            multi_eval=create.multi_eval,
            after_trial=create.after_trial,
            environment_id=create.environment_id,
            dataset_id=create.dataset_id,
            operator=create.operator,
            notes=create.notes,
            status="planned",
            created_at=now(),
            trials=build_schedule(
                scene_set.scenes, [model.model_id for model in named], create.trials_per_scene, create.order
            ),
        )
        await self._evaluations(project_id).save(evaluation)
        return await self.get_evaluation(project_id, evaluation.id)

    async def _environment_exists(self, project_id: UUID, environment_id: UUID) -> bool:
        row = await self.session.execute(
            select(ProjectEnvironmentDB.id).where(
                ProjectEnvironmentDB.id == str(environment_id), ProjectEnvironmentDB.project_id == str(project_id)
            )
        )
        return row.first() is not None

    async def update_evaluation(self, project_id: UUID, evaluation_id: UUID, update: EvaluationUpdate) -> Evaluation:
        evaluation = await self.get_evaluation(project_id, evaluation_id)
        fields = update.model_dump(exclude_none=True, exclude={"status"})
        if update.status == "finished" and evaluation.status != "finished":
            if any(trial.status == "running" for trial in evaluation.trials):
                raise EvaluationError("A trial is running; stop it first.", error_code="trial_running")
            fields.update(
                status="finished",
                finished_at=now(),
                finished_early=any(trial.status == "pending" for trial in evaluation.trials),
            )
        if fields:
            await self._evaluations(project_id).set_fields(evaluation_id, **fields)
        return await self.get_evaluation(project_id, evaluation_id)

    async def delete_evaluation(self, project_id: UUID, evaluation_id: UUID) -> None:
        """Delete the evaluation and its trials; its recordings are kept, marked as from a deleted evaluation."""
        evaluation = await self.get_evaluation(project_id, evaluation_id)
        if any(trial.status == "running" for trial in evaluation.trials):
            raise EvaluationError("A trial is running; stop it first.", error_code="trial_running")
        await EvaluationRecordingService(self.session).keep_for_deleted(evaluation_id)
        await self._evaluations(project_id).delete_by_id(evaluation_id)
        await self._collect_photos(project_id, released=_photos(evaluation.scenes))

    async def set_evaluation_scenes(self, project_id: UUID, evaluation_id: UUID, scenes: list[Scene]) -> None:
        """Replace the evaluation's copy of its scenes (the runner keeps a scene's start pose in it)."""
        await self._evaluations(project_id).set_fields(
            evaluation_id, scenes=[scene.model_dump(mode="json") for scene in scenes]
        )

    async def results(self, project_id: UUID, evaluation_id: UUID) -> EvaluationResults:
        evaluation = await self.get_evaluation(project_id, evaluation_id)
        return evaluation_results(evaluation, await self.trained_on_set(evaluation))

    async def trained_on_set(self, evaluation: Evaluation) -> set[UUID]:
        """The evaluation's models trained on recordings of its scene set: the model's dataset, or its training
        snapshot's, has this set as its origin (kept when that evaluation is deleted)."""
        key = evaluation.scene_set_origin_id
        if key is None:
            return set()
        ids = [str(model.model_id) for model in evaluation.models]
        models = (await self.session.scalars(select(ModelDB).where(ModelDB.id.in_(ids)))).unique().all()
        snapshot_ids = [model.snapshot_id for model in models if model.snapshot_id]
        snapshots = (
            {
                row.id: row.dataset_id
                for row in (await self.session.scalars(select(SnapshotDB).where(SnapshotDB.id.in_(snapshot_ids)))).all()
            }
            if snapshot_ids
            else {}
        )
        dataset_ids = {model.dataset_id for model in models} | set(snapshots.values())
        dataset_ids.discard(None)
        origins = {
            row.id: row.origin
            for row in (await self.session.scalars(select(DatasetDB).where(DatasetDB.id.in_(dataset_ids))))
            .unique()
            .all()
        }

        def trained(model: ModelDB) -> bool:
            for dataset_id in (model.dataset_id, snapshots.get(model.snapshot_id or "")):
                origin = origins.get(dataset_id) if dataset_id else None
                if isinstance(origin, dict) and origin.get("scene_set_id") == key:
                    return True
            return False

        return {UUID(model.id) for model in models if trained(model)}

    # Trial transitions, as the runner drives them

    async def trial(self, project_id: UUID, evaluation_id: UUID, index: int) -> tuple[Evaluation, EvaluationTrial]:
        evaluation = await self.get_evaluation(project_id, evaluation_id)
        if not 0 <= index < len(evaluation.trials):
            raise ResourceNotFoundError(ResourceType.EVALUATION_TRIAL, f"{evaluation_id}/{index}")
        return evaluation, evaluation.trials[index]

    async def trial_started(
        self,
        project_id: UUID,
        evaluation: Evaluation,
        trial: EvaluationTrial,
        *,
        started_at: datetime | None = None,
        runtime: TrialRuntime | None = None,
        start_pose_offset: PoseOffset | None = None,
    ) -> EvaluationTrial:
        """The trial runs from ``started_at``: the session's acknowledgement of episode and control (the clock)."""
        started = trial.model_copy(
            update={
                "status": "running",
                "started_at": started_at or now(),
                "ended_at": None,
                "ended_by": None,
                "error": None,
                "episode_index": None,
                "held_at": None,
                "runtime": runtime,
                "start_pose_offset": start_pose_offset,
                "attempt": trial.attempt + 1,
            }
        )
        repo = self._evaluations(project_id)
        started.revision = await repo.save_trial(evaluation.id, started)
        if evaluation.status == "planned":
            await repo.set_fields(evaluation.id, status="running", started_at=now())
        return started

    async def trial_stopped(
        self,
        project_id: UUID,
        evaluation_id: UUID,
        trial: EvaluationTrial,
        *,
        ended_by: TrialEndedBy,
        episode_index: int | None,
        error: str | None,
        held_at: datetime | None = None,
    ) -> EvaluationTrial:
        stopped = trial.model_copy(
            update={
                "status": "stopped",
                "ended_at": held_at or now(),
                "ended_by": ended_by,
                "episode_index": episode_index,
                "error": error,
                "held_at": held_at or trial.held_at,
            }
        )
        stopped.revision = await self._evaluations(project_id).save_trial(evaluation_id, stopped)
        return stopped

    async def trial_timed_out(
        self,
        project_id: UUID,
        evaluation: Evaluation,
        trial: EvaluationTrial,
        *,
        episode_index: int | None,
    ) -> EvaluationTrial:
        """The time limit stopped the running attempt and its episode was saved: stopped and scored Fail + Timeout in
        one commit, so no reader ever sees it stopped and waiting for a score the server is about to write.

        Raises:
            EvaluationError: The attempt no longer runs (Abort or a newer attempt won the race).
        """
        timeout = timeout_label(evaluation)
        set_item_outcomes = evaluation.multi_eval is not None
        final_items: list[str] | None = None
        if evaluation.multi_eval is not None:
            target = trial_target_count(evaluation.multi_eval, trial.scene_id)
            final_items = list(
                normalize_item_outcomes(trial.item_outcomes, target_count=target, pad_missing_as_fail=True)
            )
        written = await self._evaluations(project_id).write_trial(
            evaluation.id,
            trial.index,
            TrialWrite(
                statuses=frozenset({"running"}),
                attempt=trial.attempt,
                values={
                    "status": "scored",
                    "result": "fail",
                    "ended_at": now(),
                    "ended_by": "time_limit",
                    "episode_index": episode_index,
                    "error": None,
                },
                add_label_ids=[timeout.id] if timeout is not None else [],
                item_outcomes=final_items,
                set_item_outcomes=set_item_outcomes,
                finish_when_scored=True,
            ),
        )
        if not written:
            raise self._refusal(await self._read_trial(project_id, evaluation.id, trial.index), trial.attempt)
        return await self._read_trial(project_id, evaluation.id, trial.index)

    async def trial_scored(
        self,
        project_id: UUID,
        evaluation: Evaluation,
        trial: EvaluationTrial,
        score: TrialScore,
        *,
        add_label_ids: list[UUID] | None = None,
    ) -> EvaluationTrial:
        """Record the result of a stopped (or already scored) trial, and its labels and note if sent.

        The result, the labels, the note and the evaluation's completion commit together, and only if the trial is
        still the attempt scored (``score.attempt``, else the one in ``trial``). ``add_label_ids`` are added to the
        labels the trial has (the time limit adds Timeout). A trial its closed session interrupted stays unscored: it
        is an aborted attempt, run again with Prepare retry. Only the time limit adds Timeout: ``score`` may take it
        off, and put it back only on a trial the time limit ended.

        Raises:
            EvaluationError: A label is not one of the evaluation's, or Timeout is added to a trial the time limit
                did not end (400); the trial has not run, was interrupted, or has started again since.
        """
        check_label_ids(
            evaluation,
            [*(score.label_ids or []), *score.add_label_ids, *score.remove_label_ids, *(add_label_ids or [])],
        )
        await self._check_editable(project_id, evaluation.id, trial.index)
        effective_result = score.result
        set_item_outcomes = False
        final_items: list[str] | None = None
        if evaluation.multi_eval is not None:
            target = trial_target_count(evaluation.multi_eval, trial.scene_id)
            sent_items = "item_outcomes" in score.model_fields_set and score.item_outcomes is not None
            if sent_items or trial.status != "scored" or score.result is not None:
                raw_items = score.item_outcomes if sent_items else trial.item_outcomes
                normalized = normalize_item_outcomes(raw_items, target_count=target, pad_missing_as_fail=True)
                final_items = list(normalized)
                set_item_outcomes = True
                if effective_result is None or sent_items:
                    effective_result = derive_multi_eval_result(normalized, target)
        elif "item_outcomes" in score.model_fields_set and score.item_outcomes is not None:
            raise EvaluationError(
                "item_outcomes can only be set on a multi-eval evaluation.",
                error_code="not_multi_eval",
                http_status=400,
            )
        _check_timeout_success(
            evaluation,
            trial,
            result=effective_result or trial.result,
            label_ids=score.label_ids,
            add_label_ids=[*score.add_label_ids, *(add_label_ids or [])],
            remove_label_ids=score.remove_label_ids,
        )
        adds_timeout = check_timeout_not_added(
            evaluation, trial, label_ids=score.label_ids, add_label_ids=score.add_label_ids
        )
        attempt = score.attempt
        written = await self._evaluations(project_id).write_trial(
            evaluation.id,
            trial.index,
            TrialWrite(
                # No result: only an already scored trial, whose result (perhaps corrected elsewhere) stays.
                statuses=frozenset({"stopped", "scored"} if effective_result is not None else {"scored"}),
                attempt=attempt,
                values={"status": "scored", "result": effective_result} if effective_result is not None else {},
                label_ids=score.label_ids,
                add_label_ids=[*score.add_label_ids, *(add_label_ids or [])],
                remove_label_ids=score.remove_label_ids,
                notes=score.notes,
                vibe_score=score.vibe_score,
                set_vibe_score="vibe_score" in score.model_fields_set,
                item_outcomes=final_items,
                set_item_outcomes=set_item_outcomes,
                not_interrupted=True,
                finish_when_scored=True,
                ended_by="time_limit" if adds_timeout else None,
            ),
        )
        if not written:
            fresh = await self._read_trial(project_id, evaluation.id, trial.index)
            if fresh.attempt == attempt:
                check_timeout_not_added(evaluation, fresh, label_ids=score.label_ids, add_label_ids=score.add_label_ids)
            raise self._refusal(fresh, attempt)
        return await self._read_trial(project_id, evaluation.id, trial.index)

    async def annotate_trial(
        self, project_id: UUID, evaluation_id: UUID, index: int, annotation: TrialAnnotation
    ) -> EvaluationTrial:
        """Put labels on or off, or set the note, of one attempt of a trial; it keeps running, and keeps its result.

        Raises:
            EvaluationError: A label is not one of the evaluation's, is both added and removed, or is Timeout on a
                trial the time limit did not end (400); the trial has not started, or another attempt has started
                since (409).
        """
        evaluation = await self.get_evaluation(project_id, evaluation_id)
        if not 0 <= index < len(evaluation.trials):
            raise ResourceNotFoundError(ResourceType.EVALUATION_TRIAL, f"{evaluation_id}/{index}")
        check_label_ids(evaluation, [*annotation.add_label_ids, *annotation.remove_label_ids])
        if set(annotation.add_label_ids) & set(annotation.remove_label_ids):
            raise EvaluationError(
                "A label cannot be put on and taken off at once.", error_code="label_conflict", http_status=400
            )
        if evaluation.trials[index].status != "running":
            await self._check_editable(project_id, evaluation_id, index)
            _check_timeout_success(
                evaluation,
                evaluation.trials[index],
                result=evaluation.trials[index].result,
                label_ids=None,
                add_label_ids=annotation.add_label_ids,
                remove_label_ids=annotation.remove_label_ids,
            )
        set_item_outcomes = "item_outcomes" in annotation.model_fields_set
        annotated_items: list[str] | None = None
        if set_item_outcomes:
            if evaluation.multi_eval is None:
                raise EvaluationError(
                    "item_outcomes can only be set on a multi-eval evaluation.",
                    error_code="not_multi_eval",
                    http_status=400,
                )
            if annotation.item_outcomes is not None:
                target = trial_target_count(evaluation.multi_eval, evaluation.trials[index].scene_id)
                annotated_items = list(
                    normalize_item_outcomes(annotation.item_outcomes, target_count=target, pad_missing_as_fail=False)
                )
        adds_timeout = check_timeout_not_added(
            evaluation, evaluation.trials[index], label_ids=None, add_label_ids=annotation.add_label_ids
        )
        written = await self._evaluations(project_id).write_trial(
            evaluation_id,
            index,
            TrialWrite(
                statuses=frozenset({"running", "stopped", "scored"}),
                attempt=annotation.attempt,
                add_label_ids=annotation.add_label_ids,
                remove_label_ids=annotation.remove_label_ids,
                notes=annotation.notes,
                vibe_score=annotation.vibe_score,
                set_vibe_score="vibe_score" in annotation.model_fields_set,
                item_outcomes=annotated_items,
                set_item_outcomes=set_item_outcomes,
                ended_by="time_limit" if adds_timeout else None,
            ),
        )
        if not written:
            fresh = await self._read_trial(project_id, evaluation_id, index)
            if fresh.attempt == annotation.attempt:
                check_timeout_not_added(evaluation, fresh, label_ids=None, add_label_ids=annotation.add_label_ids)
            raise self._refusal(fresh, annotation.attempt)
        return await self._read_trial(project_id, evaluation_id, index)

    async def _check_editable(self, project_id: UUID, evaluation_id: UUID, index: int) -> None:
        """Refuse changing a scored trial while another trial is actively running.

        Raises:
            EvaluationError: ``trial_locked`` (409).
        """
        fresh = await self.get_evaluation(project_id, evaluation_id)
        trial = fresh.trials[index]
        if trial.status == "scored" and not trial.editable:
            raise EvaluationError(
                f"Trial {index} is locked while another trial is running.",
                error_code="trial_locked",
            )

    @staticmethod
    def _refusal(trial: EvaluationTrial, attempt: int) -> EvaluationError:
        """Why a write for ``attempt`` of ``trial`` (as it is now) did not apply."""
        if trial.status == "pending" or trial.attempt == 0:
            return EvaluationError(f"Trial {trial.index} has not run yet.", error_code="trial_not_run")
        if trial.attempt != attempt:
            return EvaluationError(
                f"Trial {trial.index} has started again since (attempt {trial.attempt}, not {attempt}).",
                error_code="stale_attempt",
            )
        if trial.status == "stopped" and trial.ended_by in INTERRUPTED_BY and trial.result is None:
            return EvaluationError(
                f"Trial {trial.index} was interrupted: it is not scored; Prepare retry runs it again.",
                error_code="trial_interrupted",
            )
        return EvaluationError(f"Trial {trial.index} is {trial.status}.", error_code="trial_not_scorable")

    async def _read_trial(self, project_id: UUID, evaluation_id: UUID, index: int) -> EvaluationTrial:
        return (await self.trial(project_id, evaluation_id, index))[1]

    # Labels

    async def add_label(self, project_id: UUID, evaluation_id: UUID, write: LabelWrite) -> EvaluationLabel:
        """Add a label to one evaluation.

        Raises:
            EvaluationError: Its name or key is taken in the evaluation or by a Studio hotkey, or the evaluation has
                ``MAX_LABELS`` labels (400).
        """
        evaluation = await self.get_evaluation(project_id, evaluation_id)
        if len(evaluation.labels) >= MAX_LABELS:
            raise EvaluationError(
                f"An evaluation has at most {MAX_LABELS} labels.", error_code="too_many_labels", http_status=400
            )
        label = evaluation_labels([write], taken=evaluation.labels, with_timeout=False)[0]
        if timeout_label(evaluation) is not None:
            label = label.model_copy(update={"builtin": None})
        _check_unique(evaluation.labels, label)
        check_hotkey_conflicts([label.key])
        try:
            await self._evaluations(project_id).add_label(evaluation_id, label)
        except IntegrityError as error:  # another request took the name or key first
            raise _taken(label) from error
        return label

    async def update_label(
        self, project_id: UUID, evaluation_id: UUID, label_id: UUID, update: LabelUpdate
    ) -> EvaluationLabel:
        """Rename one evaluation's label, or change its colour or key; only the fields sent change.

        Other evaluations' labels never change.

        Raises:
            ResourceNotFoundError: The evaluation has no such label.
            EvaluationError: The new name or key is taken in the evaluation or by a Studio hotkey (400).
        """
        evaluation = await self.get_evaluation(project_id, evaluation_id)
        label = next((label for label in evaluation.labels if label.id == label_id), None)
        if label is None:
            raise ResourceNotFoundError(ResourceType.EVALUATION_LABEL, label_id)
        changes = update.model_dump(include=update.model_fields_set)
        for field in ("name", "color"):
            if changes.get(field) is None:
                changes.pop(field, None)
        updated = label.model_copy(update=changes)
        _check_unique([other for other in evaluation.labels if other.id != label_id], updated)
        if "key" in changes:
            check_hotkey_conflicts([updated.key])
        if changes:
            try:
                await self._evaluations(project_id).update_label(evaluation_id, label_id, changes)
            except IntegrityError as error:
                raise _taken(updated) from error
        return next(
            label for label in (await self.get_evaluation(project_id, evaluation_id)).labels if label.id == label_id
        )

    async def label_suggestions(self, project_id: UUID) -> list[LabelSuggestion]:
        """The labels of the project's evaluations, one per name (case aside), as the latest evaluation had it."""
        suggestions: dict[str, LabelSuggestion] = {}
        seen: dict[str, set[str]] = {}
        for label, evaluation_id in await self._evaluations(project_id).project_labels():
            name = normal_label_name(label.name)
            if name not in suggestions:
                suggestions[name] = LabelSuggestion(name=label.name, color=label.color, key=label.key, evaluations=0)
            seen.setdefault(name, set()).add(evaluation_id)
            suggestions[name].evaluations = len(seen[name])
        return list(suggestions.values())

    async def trial_held(
        self, project_id: UUID, evaluation_id: UUID, trial: EvaluationTrial, held_at: datetime
    ) -> bool:
        """Note when the follower held, on the running attempt; it stays running until its episode is saved."""
        return await self._evaluations(project_id).write_trial(
            evaluation_id,
            trial.index,
            TrialWrite(statuses=frozenset({"running"}), attempt=trial.attempt, values={"held_at": held_at}),
        )

    async def trial_episode(
        self,
        project_id: UUID,
        evaluation_id: UUID,
        index: int,
        attempt: int,
        episode_index: int | None,
        error: str | None,
    ) -> bool:
        """The episode of an attempt that stopped (scored or not) was saved as ``episode_index``, or not (``error``)."""
        return await self._evaluations(project_id).write_trial(
            evaluation_id,
            index,
            TrialWrite(
                statuses=frozenset({"stopped", "scored"}),
                attempt=attempt,
                values={"episode_index": episode_index, "error": error},
            ),
        )

    async def skip_model(self, project_id: UUID, evaluation_id: UUID, model_id: UUID) -> Evaluation:
        """The model's pending trials become ``skipped``: they never run; the evaluation finishes without them.

        Raises:
            ResourceNotFoundError: The evaluation has no such model.
        """
        evaluation = await self.get_evaluation(project_id, evaluation_id)
        if all(model.model_id != model_id for model in evaluation.models):
            raise ResourceNotFoundError(ResourceType.MODEL, model_id)
        repo = self._evaluations(project_id)
        pending = [trial for trial in evaluation.trials if trial.model_id == model_id and trial.status == "pending"]
        for trial in pending:
            await repo.write_trial(
                evaluation_id,
                trial.index,
                TrialWrite(
                    statuses=frozenset({"pending"}),
                    attempt=trial.attempt,
                    values={"status": "skipped"},
                    finish_when_scored=trial is pending[-1],
                ),
            )
        return await self.get_evaluation(project_id, evaluation_id)

    async def trial_reset(self, project_id: UUID, evaluation_id: UUID, trial: EvaluationTrial) -> EvaluationTrial:
        """Back to pending, to run again; an episode it recorded stays in the dataset, no longer linked.

        Works for both unscored (aborted/interrupted) and previously scored trials. If the evaluation was
        marked ``finished``, re-opens it to ``running`` so the reset trial can be run.
        """
        aborted = trial.status in {"running", "stopped"} and trial.result is None
        pending = EvaluationTrial(
            index=trial.index,
            model_id=trial.model_id,
            model_slot=trial.model_slot,
            scene_id=trial.scene_id,
            repeat=trial.repeat,
            prompt=trial.prompt,
            aborts=trial.aborts + aborted,
            attempt=trial.attempt,
        )
        repo = self._evaluations(project_id)
        pending.revision = await repo.save_trial(evaluation_id, pending, clear_annotations=True)
        await repo.set_fields(evaluation_id, status="running", finished_at=None, finished_early=False)
        return pending


def evaluation_labels(
    writes: list[LabelWrite], *, taken: Sequence[EvaluationLabel] = (), with_timeout: bool = True
) -> list[EvaluationLabel]:
    """New labels for an evaluation: the next free colours where none is given, and Timeout if none has its name."""
    used: list[LabelColor] = [label.color for label in taken]
    labels: list[EvaluationLabel] = []
    for write in writes:
        color = write.color or _next_color(used)
        used.append(color)
        timeout = normal_label_name(write.name) == normal_label_name(TIMEOUT_LABEL)
        labels.append(
            EvaluationLabel(
                id=uuid4(), name=write.name, color=color, key=write.key, builtin="timeout" if timeout else None
            )
        )
    if with_timeout and not any(label.builtin == "timeout" for label in labels):
        labels.append(EvaluationLabel(id=uuid4(), name=TIMEOUT_LABEL, color="gray", builtin="timeout"))
    return labels


def _next_color(used: list[LabelColor]) -> LabelColor:
    """The palette's least used colour, the first of those."""
    return min(LABEL_COLORS, key=lambda color: (used.count(color), LABEL_COLORS.index(color)))


def timeout_label(evaluation: Evaluation) -> EvaluationLabel | None:
    """The label the time limit adds, if the evaluation has one."""
    return next((label for label in evaluation.labels if label.builtin == "timeout"), None)


def check_timeout_not_added(
    evaluation: Evaluation, trial: EvaluationTrial, *, label_ids: list[UUID] | None, add_label_ids: list[UUID]
) -> bool:
    """Whether the write puts Timeout on ``trial``; refused unless the time limit ended it.

    Only the time limit adds Timeout. An operator may take it off (a correction) and put it back on a trial the time
    limit ended, never on another: a Success or an operator's Fail never carries it. ``label_ids`` replaces the
    trial's labels, so it adds Timeout only if the trial does not carry it already.

    Raises:
        EvaluationError: Timeout is added to a trial the time limit did not end (400).
    """
    timeout = timeout_label(evaluation)
    if timeout is None:
        return False
    carried = set(trial.label_ids or [])
    adds = timeout.id in add_label_ids or (
        label_ids is not None and timeout.id in label_ids and timeout.id not in carried
    )
    if adds and trial.ended_by != "time_limit":
        raise EvaluationError(
            f"Only the time limit puts {timeout.name} on a trial; trial {trial.index} did not run out of time.",
            error_code="timeout_label_builtin",
            http_status=400,
        )
    return adds


def _check_timeout_success(
    evaluation: Evaluation,
    trial: EvaluationTrial,
    *,
    result: str | None,
    label_ids: list[UUID] | None,
    add_label_ids: list[UUID],
    remove_label_ids: list[UUID],
) -> None:
    """Refuse Success on a trial that keeps Timeout: a timed-out trial is a Fail unless Timeout is taken off.

    Raises:
        EvaluationError: ``timeout_success`` (400).
    """
    timeout = timeout_label(evaluation)
    if timeout is None or result != "success":
        return
    labels = set(label_ids) if label_ids is not None else (set(trial.label_ids) | set(add_label_ids))
    labels -= set(remove_label_ids)
    if timeout.id in labels:
        raise EvaluationError(
            f"A trial carrying {timeout.name} cannot be a Success; take {timeout.name} off first.",
            error_code="timeout_success",
            http_status=400,
        )


def check_hotkey_conflicts(keys: list[str | None]) -> None:
    """Refuse a label key a Studio hotkey has (the settings' overrides; S, F, Space and Esc are refused anyway).

    Raises:
        EvaluationError: Which key, and which action has it (400).
    """
    bindings = get_settings().hotkeys.bindings
    for key in keys:
        if key is None:
            continue
        action = next((action for action, combo in bindings.items() if combo.lower() == key), None)
        if action is not None:
            raise EvaluationError(
                f"Key {key.upper()} is Studio's hotkey for {action}; pick another key.",
                error_code="label_key_taken",
                http_status=400,
            )


def _taken(label: EvaluationLabel) -> EvaluationError:
    return EvaluationError(
        f"This evaluation has a label {label.name!r} or key {label.key!r} already.",
        error_code="label_exists",
        http_status=409,
    )


def check_label_ids(evaluation: Evaluation, label_ids: list[UUID] | None) -> None:
    """Raises:
    EvaluationError: A label is not one of the evaluation's (400).
    """
    unknown = set(label_ids or []) - {label.id for label in evaluation.labels}
    if unknown:
        raise EvaluationError(
            f"Not labels of this evaluation: {', '.join(sorted(map(str, unknown)))}.",
            error_code="unknown_label",
            http_status=400,
        )


def _check_unique(others: list[EvaluationLabel], label: EvaluationLabel) -> None:
    if any(normal_label_name(other.name) == normal_label_name(label.name) for other in others):
        raise EvaluationError(
            f"This evaluation has a label {label.name!r} already.", error_code="label_exists", http_status=400
        )
    if label.key is not None and any(other.key == label.key for other in others):
        raise EvaluationError(
            f"Key {label.key.upper()} toggles another label of this evaluation.",
            error_code="label_key_taken",
            http_status=400,
        )


def _photos(scenes: list[Scene]) -> set[str]:
    """Every photo the scenes show: each one's photo and its cameras' frames."""
    return {scene.photo for scene in scenes if scene.photo is not None} | {
        photo for scene in scenes for photo in (scene.camera_photos or {}).values()
    }


def _with_stored_photo(project_id: UUID, scene: Scene, stored: Scene | None) -> Scene:
    """``scene`` with the photo and start it was sent with, else the stored scene's; the photo's camera and its
    cameras' frames go with it.

    Raises:
        EvaluationError: A photo sent is not one the project stores (400).
    """
    sent = scene.photo is not None
    source = scene if sent else stored
    photo = source.photo if source is not None else None
    camera = source.photo_camera if source is not None else None
    frames = source.camera_photos if source is not None else None
    start = scene.start if scene.start is not None else (stored.start if stored is not None else None)
    if sent:
        for name in [scene.photo, *(scene.camera_photos or {}).values()]:
            if not (scene_photo_dir(project_id) / str(name)).is_file():
                raise EvaluationError(
                    f"Photo {name!r} is not stored in this project; take it again.",
                    error_code="photo_not_found",
                    http_status=400,
                )
    return scene.model_copy(update={"photo": photo, "start": start, "photo_camera": camera, "camera_photos": frames})


def _named(scenes: list[Scene]) -> list[Scene]:
    """A scene saved without a name is ``Scene N``, N its position now; stored, the name stays."""
    return [
        scene if scene.name.strip() else scene.model_copy(update={"name": f"Scene {position}"})
        for position, scene in enumerate(scenes, start=1)
    ]


def _scene(scene_set: SceneSet, scene_id: str) -> Scene:
    scene = next((scene for scene in scene_set.scenes if scene.id == scene_id), None)
    if scene is None:
        raise ResourceNotFoundError(ResourceType.SCENE, scene_id)
    return scene


def _is_photo_id(name: str) -> bool:
    stem, _, extension = name.partition(".")
    return len(stem) == 32 and all(c in "0123456789abcdef" for c in stem) and extension in _PHOTO_FORMATS.values()


def _store_photo(project_id: UUID, image: bytes) -> str:
    """Write a JPEG or PNG under a new name; the name.

    Raises:
        EvaluationError: Too big, or not a JPEG or PNG image (400).
    """
    from PIL import Image, UnidentifiedImageError

    if len(image) > MAX_PHOTO_BYTES:
        raise EvaluationError(
            f"The photo is larger than {MAX_PHOTO_BYTES // (1024 * 1024)} MB.",
            error_code="photo_too_large",
            http_status=400,
        )
    try:
        with Image.open(io.BytesIO(image)) as opened:
            kind = opened.format
            opened.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise EvaluationError("The photo is not an image.", error_code="photo_invalid", http_status=400) from error
    if kind not in _PHOTO_FORMATS:
        raise EvaluationError(
            f"The photo must be a JPEG or PNG, not {kind}.", error_code="photo_invalid", http_status=400
        )
    directory = scene_photo_dir(project_id)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{uuid4().hex}.{_PHOTO_FORMATS[kind]}"
    temporary = directory / f".{name}.tmp"
    temporary.write_bytes(image)
    os.replace(temporary, directory / name)
    return name
