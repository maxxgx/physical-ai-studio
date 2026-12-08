"""Evaluation recordings: read-only, listed apart from training data, and kept when their evaluation is deleted."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from api.dependencies import get_evaluation_runner, get_robot_simulation_service, get_runtime_session_registry
from db.engine import get_async_db_session
from db.schema import DatasetDB
from exceptions import RuntimeSessionCommandError
from main import app
from runtime_session.registry import RuntimeSessionRegistry
from runtime_session.session import check_recording_owner
from schemas.dataset import Dataset, DatasetOrigin
from services.evaluation_runner import EvaluationRunner

from .test_api import _evaluation, _scene_set

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .conftest import Seeded


@pytest.fixture
def client(db, db_factory) -> Iterator[TestClient]:
    async def session():
        async with db() as opened:
            yield opened

    app.dependency_overrides[get_async_db_session] = session
    app.dependency_overrides[get_evaluation_runner] = lambda: EvaluationRunner(RuntimeSessionRegistry(), db=db_factory)
    app.dependency_overrides[get_robot_simulation_service] = lambda: None
    app.dependency_overrides[get_runtime_session_registry] = RuntimeSessionRegistry
    yield TestClient(app)
    app.dependency_overrides.clear()


async def _recording(
    db, seeded: Seeded, name: str, episodes: int, origin: dict[str, Any] | None, created_day: int = 1
) -> Dataset:
    """A ``kind=evaluation`` dataset with ``episodes`` in its metadata and a few bytes of data."""
    dataset = Dataset(
        id=uuid4(),
        name=name,
        default_task="",
        project_id=seeded.project_id,
        environment_id=seeded.environment_id,
        kind="evaluation",
        origin=DatasetOrigin.model_validate(origin) if origin is not None else None,
    )
    root = Path(dataset.path)
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": episodes}))
    (root / "data.bin").write_bytes(b"x" * 1000)
    async with db() as session:
        session.add(
            DatasetDB(
                id=str(dataset.id),
                name=name,
                path=dataset.path,
                project_id=str(seeded.project_id),
                environment_id=str(seeded.environment_id),
                default_task="",
                kind="evaluation",
                origin=dataset.origin.model_dump(mode="json") if dataset.origin is not None else None,
                created_at=datetime(2026, 12, created_day, 10, 20),
            )
        )
        await session.commit()
    return dataset


def _origin(evaluation_id: str, day: int) -> dict[str, Any]:
    return {
        "evaluation_id": evaluation_id,
        "evaluation_started_at": datetime(2026, 12, day, 10, tzinfo=UTC).isoformat(),
        "scene_set_id": "set",
        "scene_set_name": "Spots",
    }


async def test_recordings_are_listed_apart_newest_first_with_their_status(client, db, seeded) -> None:
    scene_set = _scene_set(client, seeded)
    kept = _evaluation(client, seeded, scene_set).json()
    gone = _evaluation(client, seeded, scene_set, name="Gone").json()
    linked = await _recording(db, seeded, "Eval · Spots · 2026-12-07 21.00", 3, _origin(kept["id"], 7))
    deleted = await _recording(db, seeded, "Eval · Spots · 2026-12-05 23.10", 2, _origin(gone["id"], 5))
    orphan = await _recording(db, seeded, "Eval · Spots · 2026-12-04 10.20", 12, None, created_day=4)
    assert client.delete(f"/api/projects/{seeded.project_id}/evaluations/{gone['id']}").status_code == 204

    response = client.get(f"/api/projects/{seeded.project_id}/evaluation-recordings")
    assert response.status_code == 200, response.text
    rows = response.json()
    assert [(row["dataset"]["id"], row["status"], row["episodes"]) for row in rows] == [
        (str(linked.id), "linked", 3),
        (str(deleted.id), "from_deleted", 2),
        (str(orphan.id), "unlinked", 12),
    ]
    assert all(row["size_bytes"] >= 1000 for row in rows)
    assert [row["evaluation_id"] for row in rows] == [kept["id"], gone["id"], None]
    assert all(row["dataset"]["read_only"] and row["dataset"]["kind"] == "evaluation" for row in rows)
    # Training data is not a recording; another project sees none.
    assert str(seeded.dataset_id) not in {row["dataset"]["id"] for row in rows}
    assert client.get(f"/api/projects/{seeded.other_project_id}/evaluation-recordings").json() == []


async def test_a_recording_refuses_every_edit_and_delete(client, db, seeded) -> None:
    recording = await _recording(db, seeded, "Eval · Spots · 2026-12-04 10.43", 2, None)
    base = f"/api/dataset/{recording.id}"
    for response in (
        client.request("DELETE", f"{base}/episodes", json=[0]),
        client.patch(f"{base}/episodes/0", json={"task": "other"}),
        client.put(base, json={"name": "Renamed"}),
    ):
        assert (response.status_code, response.json()["error_code"]) == (409, "dataset_read_only")
    refused = client.delete(base, params={"remove_files": True})
    assert (refused.status_code, refused.json()["error_code"]) == (409, "recordings_kept")
    assert (Path(recording.path) / "data.bin").is_file()
    assert client.get(base).json()["name"] == "Eval · Spots · 2026-12-04 10.43"


def test_only_training_datasets_are_created_over_rest(client, seeded) -> None:
    body = {
        "name": "Demos",
        "default_task": "",
        "project_id": str(seeded.project_id),
        "environment_id": str(seeded.environment_id),
    }
    refused = client.post("/api/dataset", json={**body, "kind": "evaluation"})
    assert (refused.status_code, refused.json()["error_code"]) == (400, "kind_not_allowed")
    assert client.post("/api/dataset", json={**body, "kind": "model_link"}).status_code == 400
    created = client.post("/api/dataset", json=body)
    assert created.status_code == 201, created.text
    assert (created.json()["kind"], created.json()["read_only"], created.json()["origin"]) == ("training", False, None)


async def test_deleting_an_evaluation_keeps_its_recordings(client, db, seeded) -> None:
    evaluation = _evaluation(client, seeded, _scene_set(client, seeded)).json()
    recording = await _recording(db, seeded, "Eval · Spots · 2026-12-07 21.00", 4, _origin(evaluation["id"], 7))
    url = f"/api/projects/{seeded.project_id}/evaluations/{evaluation['id']}"

    refused = client.delete(url, params={"recordings": "delete"})
    assert (refused.status_code, refused.json()["error_code"]) == (409, "ownership_unknown")
    assert client.get(url).status_code == 200

    assert client.delete(url, params={"recordings": "keep"}).status_code == 204
    assert client.get(url).status_code == 404
    async with db() as session:
        row = (await session.scalars(select(DatasetDB).where(DatasetDB.id == str(recording.id)))).one()
    assert row.kind == "evaluation"
    assert row.origin["evaluation_deleted"] is True
    assert row.origin["evaluation_id"] == evaluation["id"]
    assert (Path(recording.path) / "data.bin").is_file()
    assert client.get(f"/api/dataset/{recording.id}").json()["origin"]["evaluation_deleted"] is True


def _dataset(kind: str, owner: UUID | None, *, deleted: bool = False) -> Dataset:
    origin = DatasetOrigin(evaluation_id=owner, evaluation_deleted=deleted) if owner is not None else None
    return Dataset(name="Eval", default_task="", project_id=uuid4(), environment_id=uuid4(), kind=kind, origin=origin)


def test_only_its_evaluation_records_into_a_recording() -> None:
    owner = uuid4()
    check_recording_owner(_dataset("training", None), None)  # training data: anyone
    check_recording_owner(_dataset("evaluation", owner), owner)
    for dataset, evaluation_id in (
        (_dataset("evaluation", owner), None),  # load_dataset without evaluation_id
        (_dataset("evaluation", owner), uuid4()),  # another evaluation
        (_dataset("evaluation", None), owner),  # unlinked: nobody
        (_dataset("evaluation", owner, deleted=True), owner),  # its evaluation was deleted
        (_dataset("model_link", None), None),
    ):
        with pytest.raises(RuntimeSessionCommandError) as refused:
            check_recording_owner(dataset, evaluation_id)
        assert refused.value.error_code == "dataset_read_only"
