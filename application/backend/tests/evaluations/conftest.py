"""A migrated database per test, with a project, an environment, a dataset and models to evaluate."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from db.migration import MigrationManager
from db.schema import DatasetDB, ModelDB, ProjectDB, ProjectEnvironmentDB
from runtime_session.session import Resolvers, RuntimeSession
from schemas.dataset import Dataset
from services.dataset_service import DatasetService
from services.evaluation_runner import EvaluationRunner
from services.model_service import ModelService
from settings import Settings
from tests.workers.fake_dataset import FakeDatasetWorker
from tests.workers.fake_model import FakeModelWorker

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


@pytest.fixture
def fake_workers():
    with (
        patch("runtime_session.model.ModelWorker", FakeModelWorker),
        patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker),
    ):
        yield


async def _unresolvable(_what: object) -> None:
    raise AssertionError("the runner loads datasets and models by id only")


@pytest.fixture
async def session(new_session, fake_cameras, fake_workers, db_factory, seeded: Seeded) -> RuntimeSession:
    """A session in the seeded project that looks datasets and models up in the test database, as the socket's does."""

    async def dataset(dataset_id):
        async with db_factory() as db:
            return await DatasetService(db).get_dataset_by_id(dataset_id)

    async def model(model_id):
        async with db_factory() as db:
            return await ModelService(db).get_model_by_id(model_id)

    opened = await new_session(Resolvers(environment=_unresolvable, dataset=dataset, model=model))
    opened.project_id = seeded.project_id
    return opened


@pytest.fixture
def runner(registry, db_factory) -> EvaluationRunner:
    return EvaluationRunner(registry, db=db_factory)
