"""Scene sets and evaluations, with their trials, in the project's database."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from db.schema import EvaluationDB, EvaluationLabelDB, EvaluationTrialDB, EvaluationTrialLabelDB, SceneSetDB
from repositories.base import ProjectBaseRepository
from repositories.mappers.evaluation_mapper import (
    EvaluationLabelMapper,
    EvaluationMapper,
    EvaluationTrialMapper,
    SceneSetMapper,
)
from schemas.evaluation import Evaluation, EvaluationLabel, EvaluationTrial, SceneSet, normal_label_name


@dataclass(frozen=True)
class TrialWrite:
    """What ``EvaluationRepository.write_trial`` writes, and what the trial must still be for it to apply."""

    statuses: frozenset[str]
    attempt: int | None
    """``None``: any attempt."""
    values: dict[str, Any] = field(default_factory=dict)
    label_ids: list[UUID] | None = None
    """Replaces the trial's labels; else ``add_label_ids`` and ``remove_label_ids`` change only those."""
    add_label_ids: list[UUID] = field(default_factory=list)
    remove_label_ids: list[UUID] = field(default_factory=list)
    notes: str | None = None
    vibe_score: int | None = None
    set_vibe_score: bool = False
    item_outcomes: list[str] | None = None
    set_item_outcomes: bool = False
    not_interrupted: bool = False
    finish_when_scored: bool = False
    ended_by: str | None = None
    """Applies only if the trial ended this way (the time limit, for a write that adds Timeout)."""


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

    async def save_trial(self, evaluation_id: UUID, trial: EvaluationTrial, *, clear_annotations: bool = False) -> int:
        """Write the trial's state: every field but its labels, note and revision, in one commit.

        Labels and the note change while the trial runs and stops (the operator taps a label as the episode saves), so
        only ``write_trial`` writes them, guarded by the attempt; ``clear_annotations`` drops them with this write (the
        trial runs again). The revision goes up in the ``UPDATE`` itself, past any write since ``trial`` was read.

        Returns:
            The revision the trial has now.
        """
        fresh = EvaluationTrialMapper.to_schema(trial)
        values: dict[str, Any] = {
            column: getattr(fresh, column)
            for column in (c.key for c in EvaluationTrialDB.__table__.columns)
            if column not in {"evaluation_id", "position", "notes", "vibe_score", "item_outcomes", "revision"}
        }
        values["revision"] = EvaluationTrialDB.revision + 1
        if clear_annotations:
            values["notes"] = ""
            values["vibe_score"] = None
            values["item_outcomes"] = None
        try:
            revision = (
                await self.db.execute(
                    update(EvaluationTrialDB)
                    .where(
                        EvaluationTrialDB.evaluation_id == str(evaluation_id),
                        EvaluationTrialDB.position == trial.index,
                        EvaluationTrialDB.evaluation_id.in_(
                            select(EvaluationDB.id).where(EvaluationDB.project_id == self.project_id)
                        ),
                    )
                    .values(**values)
                    .returning(EvaluationTrialDB.revision)
                    .execution_options(synchronize_session=False)
                )
            ).scalar_one_or_none()
            if revision is None:
                raise ValueError(f"Evaluation {evaluation_id} has no trial {trial.index}")
            if clear_annotations:
                await self.db.execute(
                    delete(EvaluationTrialLabelDB).where(
                        EvaluationTrialLabelDB.evaluation_id == str(evaluation_id),
                        EvaluationTrialLabelDB.position == trial.index,
                    )
                )
            await self.db.commit()
        except Exception:
            await self.db.rollback()
            raise
        return revision

    async def write_trial(self, evaluation_id: UUID, index: int, write: TrialWrite) -> bool:
        """Write a trial's values, labels and note in one transaction, only if it still is what the caller saw.

        The guard (the trial's status is one of ``write.statuses``, its attempt is ``write.attempt``, and with
        ``not_interrupted`` no closed session stopped it unscored) and the write are one ``UPDATE``: it takes SQLite's
        write lock, so the label rows and, with ``finish_when_scored``, the evaluation's completion commit with it or
        not at all.

        Returns:
            Whether the trial matched; nothing is written when it did not.
        """
        guard = [
            EvaluationTrialDB.evaluation_id == str(evaluation_id),
            EvaluationTrialDB.position == index,
            EvaluationTrialDB.status.in_(write.statuses),
            EvaluationTrialDB.evaluation_id.in_(
                select(EvaluationDB.id).where(EvaluationDB.project_id == self.project_id)
            ),
        ]
        if write.attempt is not None:
            guard.append(EvaluationTrialDB.attempt == write.attempt)
        if write.not_interrupted:
            guard.append(
                or_(
                    EvaluationTrialDB.result.is_not(None),
                    EvaluationTrialDB.ended_by.is_(None),
                    EvaluationTrialDB.ended_by != "session_closed",
                )
            )
        if write.ended_by is not None:
            guard.append(EvaluationTrialDB.ended_by == write.ended_by)
        sets: dict[str, Any] = dict(write.values)
        if write.notes is not None:
            sets["notes"] = write.notes
        if write.set_vibe_score:
            sets["vibe_score"] = write.vibe_score
        if write.set_item_outcomes:
            sets["item_outcomes"] = write.item_outcomes
        # Always a write, even with only labels to change: the guard holds under the write lock for the label rows.
        sets["revision"] = EvaluationTrialDB.revision + 1
        links = (
            EvaluationTrialLabelDB.evaluation_id == str(evaluation_id),
            EvaluationTrialLabelDB.position == index,
        )
        try:
            updated = await self.db.execute(
                update(EvaluationTrialDB).where(*guard).values(**sets).execution_options(synchronize_session=False)
            )
            if updated.rowcount != 1:  # type: ignore[attr-defined]
                await self.db.rollback()
                return False
            if write.label_ids is not None:
                await self.db.execute(delete(EvaluationTrialLabelDB).where(*links))
            elif write.remove_label_ids:
                await self.db.execute(
                    delete(EvaluationTrialLabelDB).where(
                        *links, EvaluationTrialLabelDB.label_id.in_([str(i) for i in write.remove_label_ids])
                    )
                )
            added = list(dict.fromkeys(str(i) for i in [*(write.label_ids or []), *write.add_label_ids]))
            if added:
                await self.db.execute(
                    sqlite_insert(EvaluationTrialLabelDB)
                    .values([{"evaluation_id": str(evaluation_id), "position": index, "label_id": i} for i in added])
                    .on_conflict_do_nothing()
                )
            if write.finish_when_scored:
                unscored = select(EvaluationTrialDB.position).where(
                    EvaluationTrialDB.evaluation_id == str(evaluation_id),
                    EvaluationTrialDB.status.not_in(["scored", "skipped"]),
                )
                await self.db.execute(
                    update(EvaluationDB)
                    .where(EvaluationDB.id == str(evaluation_id), EvaluationDB.status != "finished", ~unscored.exists())
                    .values(status="finished", finished_at=datetime.now(UTC))
                    .execution_options(synchronize_session=False)
                )
            await self.db.commit()
        except Exception:
            await self.db.rollback()
            raise
        return True

    async def add_label(self, evaluation_id: UUID, label: EvaluationLabel) -> None:
        """Add a label after the evaluation's others.

        Raises:
            IntegrityError: The evaluation has a label of this name (case aside) or with this key already.
        """
        try:
            last = (
                await self.db.execute(
                    select(func.max(EvaluationLabelDB.position)).where(
                        EvaluationLabelDB.evaluation_id == str(evaluation_id)
                    )
                )
            ).scalar_one_or_none()
            self.db.add(EvaluationLabelMapper.to_schema(label, str(evaluation_id), 0 if last is None else last + 1))
            await self.db.commit()
        except Exception:
            await self.db.rollback()
            raise

    async def update_label(self, evaluation_id: UUID, label_id: UUID, changes: dict[str, Any]) -> None:
        """Write only the fields sent (name, colour, key) of one evaluation's label.

        Raises:
            IntegrityError: Another label of the evaluation has the new name (case aside) or key.
        """
        values = dict(changes)
        if "name" in values:
            values["name_key"] = normal_label_name(values["name"])
        try:
            await self.db.execute(
                update(EvaluationLabelDB)
                .where(EvaluationLabelDB.id == str(label_id), EvaluationLabelDB.evaluation_id == str(evaluation_id))
                .values(**values)
                .execution_options(synchronize_session=False)
            )
            await self.db.commit()
        except Exception:
            await self.db.rollback()
            raise

    async def project_labels(self) -> list[tuple[EvaluationLabel, str]]:
        """Every label of the project's evaluations with its evaluation's id, the latest evaluation's first."""
        rows = await self.db.execute(
            select(EvaluationLabelDB)
            .join(EvaluationDB, EvaluationDB.id == EvaluationLabelDB.evaluation_id)
            .where(EvaluationDB.project_id == self.project_id)
            .order_by(EvaluationDB.created_at.desc(), EvaluationLabelDB.position)
        )
        return [(EvaluationLabelMapper.from_schema(row), row.evaluation_id) for row in rows.scalars()]
