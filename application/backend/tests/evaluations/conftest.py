"""A migrated database per test, with a project, an environment, a dataset and models to evaluate."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from db.migration import MigrationManager
from db.schema import DatasetDB, ModelDB, ProjectDB, ProjectEnvironmentDB
from schemas.dataset import Dataset
from settings import Settings

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from contextlib import AbstractAsyncContextManager


def write_export(root: Path, joints: int = 2, cameras: tuple[str, ...] = ("images.cam 0",)) -> None:
    """A torch export that the fake model worker loads (see tests/workers/fake_model.py)."""
    path = root / "exports" / "torch"
    features = [{"init_args": {"ftype": "STATE", "shape": [joints], "name": "state"}}]
    features += [{"init_args": {"ftype": "VISUAL", "shape": [3, 120, 160], "name": name}} for name in cameras]
    features.append({"init_args": {"ftype": "LANGUAGE", "shape": [48], "name": "task"}})
    path.mkdir(parents=True)
    (path / "model.pt").write_bytes(b"fake")
    manifest = {
        "model": {
            "artifacts": {"torch": "model.pt"},
            "input_features": features,
            "preprocessors": [{"type": "to_float_tensor"}],
        }
    }
    (path / "manifest.json").write_text(json.dumps(manifest))


@dataclass
class Seeded:
    project_id: UUID
    environment_id: UUID
    dataset_id: UUID
    model_ids: list[UUID] = field(default_factory=list)
    other_project_id: UUID = field(default_factory=uuid4)


@pytest.fixture
def db(tmp_path: Path) -> async_sessionmaker[AsyncSession]:
    settings = Settings(STORAGE_DIR=tmp_path / "db", DATABASE_FILE="test.db")
    command.upgrade(MigrationManager(settings).get_alembic_config(), "head")
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    return async_sessionmaker(engine, expire_on_commit=False)


@pytest.fixture
def db_factory(db: async_sessionmaker[AsyncSession]) -> Callable[[], AbstractAsyncContextManager[AsyncSession]]:
    @asynccontextmanager
    async def open_session() -> AsyncIterator[AsyncSession]:
        async with db() as session:
            yield session

    return open_session


@pytest.fixture
async def seeded(db: async_sessionmaker[AsyncSession], tmp_path: Path) -> Seeded:
    """Two projects; the first has an environment, an empty dataset (its folder made) and two models (F and H)."""
    seed = Seeded(project_id=uuid4(), environment_id=uuid4(), dataset_id=uuid4())
    async with db() as session:
        session.add(ProjectDB(id=str(seed.project_id), name="Bucket"))
        session.add(ProjectDB(id=str(seed.other_project_id), name="Other"))
        session.add(ProjectEnvironmentDB(id=str(seed.environment_id), project_id=str(seed.project_id), name="Desk"))
        await session.flush()
        dataset = Dataset(
            id=seed.dataset_id,
            name="Evals",
            default_task="",
            project_id=seed.project_id,
            environment_id=seed.environment_id,
        )
        Path(dataset.path).mkdir(parents=True)
        session.add(
            DatasetDB(
                id=str(dataset.id),
                name=dataset.name,
                path=dataset.path,
                project_id=str(seed.project_id),
                environment_id=str(seed.environment_id),
                default_task="",
            )
        )
        for name in ("F", "H"):
            model_id = uuid4()
            root = tmp_path / "models" / str(model_id)
            write_export(root)
            session.add(
                ModelDB(
                    id=str(model_id),
                    name=name,
                    path=str(root),
                    policy="act",
                    properties={},
                    project_id=str(seed.project_id),
                    dataset_id=str(seed.dataset_id),
                )
            )
            seed.model_ids.append(model_id)
        await session.commit()
    return seed
