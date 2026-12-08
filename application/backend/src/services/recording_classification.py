"""Classify a project's old evaluation datasets by database facts, applied only to ids the operator verified.

Before v1, Start made an ordinary training dataset named ``Eval · <set> · YYYY-MM-DD HH.MM`` and the evaluation
recorded into it. The rules, first match wins:

1. referenced by ``evaluations.dataset_id`` (exactly one evaluation) -> ``evaluation``, owned by it (``origin``);
2. Studio's Start name and referenced by nothing (no evaluation, model or snapshot) -> ``evaluation``, unlinked,
   whatever its episode count;
3. empty and referenced only by ``models.dataset_id`` -> ``model_link`` (kept: deleting it deletes the models);
4. anything else stays ``training``.

Only ``training`` rows are classified: a dataset that is already an evaluation recording or a model link keeps its
kind and its origin (a deleted evaluation's tombstone included), whatever the rules would say now.

``plan`` changes nothing. ``apply`` writes only ids it is given, each of which must be in the plan with a change (or
already have it: a rerun is a no-op), in one transaction; otherwise it refuses and writes nothing. Nothing is deleted:
no row, no file.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from sqlalchemy import select

from db.schema import DatasetDB, EvaluationDB, ModelDB, SnapshotDB
from schemas.dataset import DatasetOrigin

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession

STUDIO_START_NAME = re.compile(r"^Eval · .+ · \d{4}-\d{2}-\d{2} \d{2}\.\d{2}$")
"""The name the prototype's Start gave the dataset it made (``Eval · <set> · YYYY-MM-DD HH.MM``)."""

Rule = Literal[1, 2, 3, 4]


@dataclass
class Classification:
    dataset_id: str
    name: str
    kind: str
    """The dataset's kind now."""
    rule: Rule
    target: str
    """The kind the rule gives."""
    origin: dict | None
    """The origin the rule gives."""
    current_origin: dict | None
    episodes: int
    size_bytes: int
    evaluations: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    snapshots: int = 0
    studio_named: bool = False
    note: str = ""

    @property
    def changes(self) -> bool:
        """Whether applying it writes anything (a rerun writes nothing)."""
        return self.kind != self.target or self.origin != self.current_origin

    def facts(self) -> str:
        parts = [
            f"evaluations={len(self.evaluations)}",
            f"models={len(self.models)}",
            f"snapshots={self.snapshots}",
            f"studio_name={'yes' if self.studio_named else 'no'}",
        ]
        return " ".join(parts)


class ClassificationRefusedError(Exception):
    """``apply`` was given an id it may not write; nothing was written."""


def _episodes(root: Path) -> int:
    try:
        info = json.loads((root / "meta" / "info.json").read_text())
    except (OSError, ValueError):
        return 0
    return int(info.get("total_episodes", 0)) if isinstance(info, dict) else 0


def _size(root: Path) -> int:
    total = 0
    for folder, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += (Path(folder) / name).lstat().st_size
            except OSError:
                continue
    return total


def _origin(evaluation: EvaluationDB) -> dict:
    started = evaluation.started_at or evaluation.created_at
    return DatasetOrigin(
        evaluation_id=evaluation.id,  # type: ignore[arg-type]
        evaluation_started_at=started,
        scene_set_id=evaluation.scene_set_origin_id or evaluation.scene_set_id,
        scene_set_name=evaluation.scene_set_name or None,
    ).model_dump(mode="json")


async def plan(session: AsyncSession, project_id: UUID) -> list[Classification]:
    """Every dataset of the project, with the rule it falls under and the facts that decided it."""
    project = str(project_id)
    datasets = (await session.scalars(select(DatasetDB).where(DatasetDB.project_id == project))).all()
    evaluations = (await session.scalars(select(EvaluationDB).where(EvaluationDB.project_id == project))).all()
    models = (await session.scalars(select(ModelDB))).unique().all()
    snapshots = (await session.scalars(select(SnapshotDB))).all()
    result = []
    for dataset in datasets:
        owners = [evaluation for evaluation in evaluations if evaluation.dataset_id == dataset.id]
        linked_models = [model.name for model in models if model.dataset_id == dataset.id]
        snapshot_count = sum(snapshot.dataset_id == dataset.id for snapshot in snapshots)
        root = Path(dataset.path)
        found = Classification(
            dataset_id=dataset.id,
            name=dataset.name,
            kind=dataset.kind,
            rule=4,
            target=dataset.kind,
            origin=dataset.origin,
            current_origin=dataset.origin,
            episodes=_episodes(root),
            size_bytes=_size(root),
            evaluations=[evaluation.id for evaluation in owners],
            models=linked_models,
            snapshots=snapshot_count,
            studio_named=bool(STUDIO_START_NAME.match(dataset.name)),
        )
        if dataset.kind != "training":
            # Classified already (by this CLI or by Start): never reclassified, its origin (a deleted owner's
            # tombstone included) kept as it is.
            found.note = f"already {dataset.kind}"
        elif len(owners) == 1:
            found.rule, found.target, found.origin = 1, "evaluation", _origin(owners[0])
        elif len(owners) > 1:
            found.note = "recorded into by several evaluations: left as it is"
        elif found.studio_named and not linked_models and not snapshot_count:
            found.rule, found.target, found.origin = 2, "evaluation", None
        elif linked_models and found.episodes == 0 and not snapshot_count:
            found.rule, found.target = 3, "model_link"
        if found.rule == 4:
            found.target, found.origin = dataset.kind, dataset.origin
        result.append(found)
    return result


async def apply(session: AsyncSession, project_id: UUID, ids: list[str]) -> list[Classification]:
    """Write the plan's change for each id, all or nothing.

    Raises:
        ClassificationRefusedError: No ids, an id the plan does not have, or one whose rule changes nothing.
    """
    if not ids:
        raise ClassificationRefusedError("Pass the verified dataset ids with --ids; nothing was written.")
    by_id = {found.dataset_id: found for found in await plan(session, project_id)}
    refused = []
    for dataset_id in ids:
        found = by_id.get(dataset_id)
        if found is None:
            refused.append(f"{dataset_id}: not a dataset of this project")
        elif found.rule == 4 and found.kind == "training":
            refused.append(f"{dataset_id}: rule 4, stays {found.kind}" + (f" ({found.note})" if found.note else ""))
    if refused:
        raise ClassificationRefusedError("Refused, nothing written:\n  " + "\n  ".join(refused))
    # Ids classified already are accepted and left untouched: a rerun writes nothing.
    chosen = [by_id[dataset_id] for dataset_id in dict.fromkeys(ids) if by_id[dataset_id].kind == "training"]
    try:
        for found in chosen:
            row = await session.get(DatasetDB, found.dataset_id)
            assert row is not None  # noqa: S101 - planned in this session
            row.kind = found.target
            row.origin = found.origin
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    return chosen
