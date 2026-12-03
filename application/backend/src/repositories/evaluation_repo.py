"""Scene sets and evaluations, with their trials, in the project's database."""

from collections.abc import Callable
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from db.schema import EvaluationDB, EvaluationTrialDB, SceneSetDB
from repositories.base import ProjectBaseRepository
from repositories.mappers.evaluation_mapper import EvaluationMapper, EvaluationTrialMapper, SceneSetMapper
from schemas.evaluation import Evaluation, EvaluationTrial, SceneSet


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

    async def save_trial(self, evaluation_id: UUID, trial: EvaluationTrial) -> None:
        """Write every field of one trial."""
        row = (
            await self.db.execute(
                select(EvaluationTrialDB)
                .join(EvaluationDB)
                .where(
                    EvaluationTrialDB.evaluation_id == str(evaluation_id),
                    EvaluationTrialDB.position == trial.index,
                    EvaluationDB.project_id == self.project_id,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            raise ValueError(f"Evaluation {evaluation_id} has no trial {trial.index}")
        fresh = EvaluationTrialMapper.to_schema(trial)
        for column in (c.key for c in EvaluationTrialDB.__table__.columns):
            if column not in {"evaluation_id", "position"}:
                setattr(row, column, getattr(fresh, column))
        await self.db.commit()
