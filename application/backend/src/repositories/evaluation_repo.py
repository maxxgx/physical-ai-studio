"""Scene sets and evaluations, with their trials, in the project's database."""

from collections.abc import Callable
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from db.schema import EvaluationDB, EvaluationLabelDB, EvaluationTrialDB, EvaluationTrialLabelDB, SceneSetDB
from repositories.base import ProjectBaseRepository
from repositories.mappers.evaluation_mapper import (
    EvaluationLabelMapper,
    EvaluationMapper,
    EvaluationTrialMapper,
    SceneSetMapper,
)
from schemas.evaluation import Evaluation, EvaluationLabel, EvaluationTrial, SceneSet


class SceneSetRepository(ProjectBaseRepository[SceneSet, SceneSetDB]):
    def __init__(self, db: AsyncSession, project_id: str | UUID):
        super().__init__(db, project_id, SceneSetDB)

    @property
    def to_schema(self) -> Callable[[SceneSet], SceneSetDB]:
        return SceneSetMapper.to_schema

    @property
    def from_schema(self) -> Callable[[SceneSetDB], SceneSet]:
        return SceneSetMapper.from_schema

    async def replace(self, scene_set: SceneSet) -> None:
        """Write every field of the scene set, ``updated_at`` included."""
        await self.db.merge(self.to_schema(scene_set.model_copy(update={"project_id": UUID(self.project_id)})))
        await self.db.commit()


class EvaluationRepository(ProjectBaseRepository[Evaluation, EvaluationDB]):
    def __init__(self, db: AsyncSession, project_id: str | UUID):
        super().__init__(db, project_id, EvaluationDB)

    @property
    def to_schema(self) -> Callable[[Evaluation], EvaluationDB]:
        return EvaluationMapper.to_schema

    @property
    def from_schema(self) -> Callable[[EvaluationDB], Evaluation]:
        return EvaluationMapper.from_schema

    async def get_by_id(self, obj_id: str | UUID) -> Evaluation | None:
        """Read past the session's identity map: trials change under other sessions (the runner's)."""
        query = self._get_filter_query(extra_filters={"id": self._id_to_str(obj_id)}).execution_options(
            populate_existing=True
        )
        row = (await self.db.execute(query)).scalars().first()
        return self.from_schema(row) if row is not None else None

    async def set_fields(self, evaluation_id: UUID, **fields: Any) -> None:
        """Update the evaluation's own columns (not its trials)."""
        await self.db.execute(
            update(EvaluationDB)
            .where(EvaluationDB.id == str(evaluation_id), EvaluationDB.project_id == self.project_id)
            .values(**fields)
        )
        await self.db.commit()

    async def _trial_row(self, evaluation_id: UUID, index: int) -> EvaluationTrialDB:
        row = (
            await self.db.execute(
                select(EvaluationTrialDB)
                .join(EvaluationDB)
                .where(
                    EvaluationTrialDB.evaluation_id == str(evaluation_id),
                    EvaluationTrialDB.position == index,
                    EvaluationDB.project_id == self.project_id,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            raise ValueError(f"Evaluation {evaluation_id} has no trial {index}")
        return row

    async def save_trial(self, evaluation_id: UUID, trial: EvaluationTrial) -> None:
        """Write the trial's state: every field but its labels and note.

        Those change while the trial runs and stops (the operator taps a label as the episode saves), so only
        ``set_annotations`` writes them, from what the operator sent, never from a copy read before.
        """
        row = await self._trial_row(evaluation_id, trial.index)
        fresh = EvaluationTrialMapper.to_schema(trial)
        for column in (c.key for c in EvaluationTrialDB.__table__.columns):
            if column not in {"evaluation_id", "position", "notes"}:
                setattr(row, column, getattr(fresh, column))
        await self.db.commit()

    async def set_annotations(
        self,
        evaluation_id: UUID,
        index: int,
        *,
        label_ids: list[UUID] | None = None,
        add_label_ids: list[UUID] | None = None,
        notes: str | None = None,
    ) -> None:
        """Replace the trial's labels (``label_ids``), add some (``add_label_ids``), or its note; ``None`` keeps."""
        row = await self._trial_row(evaluation_id, index)
        if notes is not None:
            row.notes = notes
        where = (
            EvaluationTrialLabelDB.evaluation_id == str(evaluation_id),
            EvaluationTrialLabelDB.position == index,
        )
        if label_ids is not None:
            await self.db.execute(delete(EvaluationTrialLabelDB).where(*where))
        current = set((await self.db.execute(select(EvaluationTrialLabelDB.label_id).where(*where))).scalars())
        added = [
            {"evaluation_id": str(evaluation_id), "position": index, "label_id": label_id}
            for label_id in dict.fromkeys(str(i) for i in [*(label_ids or []), *(add_label_ids or [])])
            if label_id not in current
        ]
        if added:
            # Core statements: the session may hold link rows the delete above removed.
            await self.db.execute(insert(EvaluationTrialLabelDB), added)
        await self.db.commit()

    async def add_label(self, evaluation_id: UUID, label: EvaluationLabel) -> None:
        """Add a label after the evaluation's others."""
        last = (
            await self.db.execute(
                select(func.max(EvaluationLabelDB.position)).where(
                    EvaluationLabelDB.evaluation_id == str(evaluation_id)
                )
            )
        ).scalar_one_or_none()
        self.db.add(EvaluationLabelMapper.to_schema(label, str(evaluation_id), 0 if last is None else last + 1))
        await self.db.commit()

    async def update_label(self, evaluation_id: UUID, label: EvaluationLabel) -> None:
        """Write the label's name, colour and key; only this evaluation has it."""
        await self.db.execute(
            update(EvaluationLabelDB)
            .where(EvaluationLabelDB.id == str(label.id), EvaluationLabelDB.evaluation_id == str(evaluation_id))
            .values(name=label.name, color=label.color, key=label.key)
        )
        await self.db.commit()

    async def project_labels(self) -> list[tuple[EvaluationLabel, str]]:
        """Every label of the project's evaluations with its evaluation's id, the latest evaluation's first."""
        rows = await self.db.execute(
            select(EvaluationLabelDB)
            .join(EvaluationDB, EvaluationDB.id == EvaluationLabelDB.evaluation_id)
            .where(EvaluationDB.project_id == self.project_id)
            .order_by(EvaluationDB.created_at.desc(), EvaluationLabelDB.position)
        )
        return [(EvaluationLabelMapper.from_schema(row), row.evaluation_id) for row in rows.scalars()]
