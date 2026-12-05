"""The project's lineage over the REST API: parents, training data, data mix, one evaluation's scores; Set parent."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from db.engine import get_async_db_session
from db.schema import EvaluationTrialDB, JobDB, ModelDB, SnapshotDB
from internal_datasets.episode_kinds import EpisodeKind, write_episode_kinds
from main import app
from settings import get_settings

from .conftest import write_export
from .test_api import _evaluation, _scene_set

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from uuid import UUID

    from .conftest import Seeded

SIM_TELEOP = EpisodeKind(robot="sim", control="teleop")
REAL_TELEOP = EpisodeKind(robot="real", control="teleop")
REAL_MODEL = EpisodeKind(robot="real", control="model")


@pytest.fixture
def client(db) -> Iterator[TestClient]:
    async def session():
        async with db() as opened:
            yield opened

    app.dependency_overrides[get_async_db_session] = session
    yield TestClient(app)
    app.dependency_overrides.clear()


def _info(root: Path, total: int) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": total, "fps": 30}))


async def _add_model(db, seeded: Seeded, name: str, **columns: Any) -> UUID:
    model_id = uuid4()
    root = get_settings().models_dir / str(model_id)
    write_export(root)
    async with db() as session:
        session.add(
            ModelDB(
                id=str(model_id),
                name=name,
                path=str(root),
                policy=columns.pop("policy", "act"),  # the seeded F and H are ACT models too
                properties={},
                project_id=str(columns.pop("project_id", seeded.project_id)),
                dataset_id=str(seeded.dataset_id),
                **columns,
            )
        )
        await session.commit()
    return model_id


async def _add_job(db, seeded: Seeded, *, extra_info: dict | None, max_steps: int | None) -> str:
    job_id = str(uuid4())
    async with db() as session:
        session.add(
            JobDB(
                id=job_id,
                project_id=str(seeded.project_id),
                type="training",
                progress=100,
                status="completed",
                message="",
                payload={"max_steps": max_steps, "dataset_id": str(seeded.dataset_id)},
                extra_info=extra_info,
            )
        )
        await session.commit()
    return job_id


@pytest.fixture
async def family(db, seeded: Seeded, tmp_path: Path) -> dict[str, UUID]:
    """F (seeded, root) -> H (seeded, trained 8000 steps from a snapshot) -> G (imported); F -> K (2000 planned)."""
    f, h = seeded.model_ids
    dataset_root = get_settings().datasets_dir / str(seeded.dataset_id)
    _info(dataset_root, 5)  # the dataset now: 2 sim demos, 1 real demo, 1 model rollout, 1 untagged
    write_episode_kinds(dataset_root, {0: SIM_TELEOP, 1: SIM_TELEOP, 2: REAL_TELEOP, 3: REAL_MODEL})
    snapshot_root = tmp_path / "snapshot"
    _info(snapshot_root, 2)  # H trained on the first two episodes only
    write_episode_kinds(snapshot_root, {0: SIM_TELEOP, 1: SIM_TELEOP})
    snapshot_id = str(uuid4())
    h_job = await _add_job(db, seeded, extra_info={"global_step": 8000, "max_steps": 8000}, max_steps=None)
    k_job = await _add_job(db, seeded, extra_info=None, max_steps=2000)
    async with db() as session:
        session.add(SnapshotDB(id=snapshot_id, path=str(snapshot_root), dataset_id=str(seeded.dataset_id)))
        await session.flush()
        await session.execute(
            update(ModelDB)
            .where(ModelDB.id == str(h))
            .values(parent_model_id=str(f), train_job_id=h_job, snapshot_id=snapshot_id, version=2)
        )
        await session.commit()
    g = await _add_model(db, seeded, "G", parent_model_id=str(h))
    k = await _add_model(db, seeded, "K", parent_model_id=str(f), train_job_id=k_job)
    return {"F": f, "H": h, "G": g, "K": k}


def _nodes(client: TestClient, seeded: Seeded, evaluation_id: str | None = None) -> dict[str, dict]:
    params = {"evaluation_id": evaluation_id} if evaluation_id else {}
    response = client.get(f"/api/projects/{seeded.project_id}/models/lineage", params=params)
    assert response.status_code == 200, response.text
    return {node["name"]: node for node in response.json()["nodes"]}


def test_the_lineage_has_every_model_with_its_parent_training_data_and_data_mix(client, seeded, family) -> None:
    response = client.get(f"/api/projects/{seeded.project_id}/models/lineage")
    assert response.status_code == 200, response.text
    assert response.json()["evaluation"] is None
    nodes = {node["name"]: node for node in response.json()["nodes"]}
    assert set(nodes) == {"F", "H", "G", "K"}
    assert nodes["F"]["parent_model_id"] is None
    assert nodes["H"]["parent_model_id"] == str(family["F"])
    assert nodes["G"]["parent_model_id"] == str(family["H"])
    assert {node["dataset_name"] for node in nodes.values()} == {"Evals"}
    # Steps: the last step H's job reported; the steps K's job planned; none for an imported model.
    assert (nodes["H"]["train_steps"], nodes["K"]["train_steps"], nodes["G"]["train_steps"]) == (8000, 2000, None)
    assert (nodes["H"]["trained_in_studio"], nodes["G"]["trained_in_studio"]) == (True, False)
    # H counts over its snapshot (what it was trained on); the others over the dataset as it is now.
    assert nodes["H"]["data_mix"] == {
        "total": 2,
        "sim_teleop": 2,
        "real_teleop": 0,
        "model": 0,
        "unknown": 0,
        "source": "snapshot",
    }
    assert nodes["G"]["data_mix"] == {
        "total": 5,
        "sim_teleop": 2,
        "real_teleop": 1,
        "model": 1,
        "unknown": 1,
        "source": "dataset",
    }
    assert all(node["score"] is None for node in nodes.values())


async def test_scores_come_from_the_selected_evaluation_only(client, db, seeded, family) -> None:
    scene_set = _scene_set(client, seeded)
    # Friday evaluates F and H (2 scenes x 2 trials each); Monday evaluates H and G.
    friday = _evaluation(client, seeded, scene_set).json()
    monday = _evaluation(
        client,
        seeded,
        scene_set,
        name="Monday",
        models=[{"model_id": str(family[name]), "backend": "torch"} for name in ("H", "G")],
    )
    assert monday.status_code == 201, monday.text
    async with db() as session:
        for trial in friday["trials"]:
            # F: 1 of its 4 trials succeeds; H: 3 of 4.
            wins = 1 if trial["model_id"] == str(family["F"]) else 3
            mine = [t for t in friday["trials"] if t["model_id"] == trial["model_id"]]
            result = "success" if mine.index(trial) < wins else "fail"
            await session.execute(
                update(EvaluationTrialDB)
                .where(EvaluationTrialDB.evaluation_id == friday["id"], EvaluationTrialDB.position == trial["index"])
                .values(status="scored", result=result)
            )
        await session.commit()

    response = client.get(f"/api/projects/{seeded.project_id}/models/lineage", params={"evaluation_id": friday["id"]})
    body = response.json()
    assert body["evaluation"]["name"] == "Friday"
    assert set(body["evaluation"]["model_ids"]) == {str(family["F"]), str(family["H"])}
    nodes = {node["name"]: node for node in body["nodes"]}
    assert (nodes["F"]["score"]["successes"], nodes["F"]["score"]["n"]) == (1, 4)
    assert (nodes["H"]["score"]["successes"], nodes["H"]["score"]["n"]) == (3, 4)
    assert nodes["H"]["score"]["success_rate"] == 0.75
    assert nodes["G"]["score"] is None  # not in Friday: never Monday's number
    assert nodes["K"]["score"] is None

    monday_nodes = _nodes(client, seeded, monday.json()["id"])
    assert monday_nodes["F"]["score"] is None
    assert monday_nodes["G"]["score"] == {"successes": 0, "n": 0, "success_rate": None, "planned": 4, "aborted": 0}


def test_an_evaluation_of_another_project_is_not_found(client, seeded, family) -> None:
    scene_set = _scene_set(client, seeded)
    friday = _evaluation(client, seeded, scene_set).json()
    response = client.get(
        f"/api/projects/{seeded.other_project_id}/models/lineage", params={"evaluation_id": friday["id"]}
    )
    assert response.status_code == 404


def _set_parent(client: TestClient, model_id: UUID, parent: UUID | None) -> Any:
    return client.put(
        f"/api/models/{model_id}/parent", json={"parent_model_id": str(parent) if parent is not None else None}
    )


def test_set_and_clear_a_parent(client, seeded, family) -> None:
    response = _set_parent(client, family["G"], family["K"])
    assert response.status_code == 200, response.text
    assert response.json()["parent_model_id"] == str(family["K"])
    assert _nodes(client, seeded)["G"]["parent_model_id"] == str(family["K"])

    response = _set_parent(client, family["G"], None)
    assert response.status_code == 200, response.text
    assert response.json()["parent_model_id"] is None
    assert _nodes(client, seeded)["G"]["parent_model_id"] is None


@pytest.mark.parametrize(
    ("child", "parent", "says"),
    [
        ("F", "F", "cannot be its own parent"),
        ("F", "H", "'H' descends from 'F'"),  # H is F's child
        ("F", "G", "'G' descends from 'F'"),  # G is F's grandchild
        ("H", "G", "'G' descends from 'H'"),
    ],
)
def test_a_parent_that_makes_a_cycle_is_refused(client, seeded, family, child, parent, says) -> None:
    response = _set_parent(client, family[child], family[parent])
    assert response.status_code == 400
    assert says in response.json()["message"]
    nodes = _nodes(client, seeded)
    assert nodes["F"]["parent_model_id"] is None  # nothing changed
    assert nodes["H"]["parent_model_id"] == str(family["F"])


async def test_a_parent_from_another_project_or_policy_or_missing_is_refused(client, db, seeded, family) -> None:
    stranger = await _add_model(db, seeded, "Stranger", project_id=seeded.other_project_id)
    response = _set_parent(client, family["G"], stranger)
    assert response.status_code == 400
    assert "another project" in response.json()["message"]

    other_policy = await _add_model(db, seeded, "Pi", policy="pi05")
    response = _set_parent(client, family["G"], other_policy)
    assert response.status_code == 400
    assert response.json()["message"] == (
        "'Pi' is a PI05 model and 'G' is ACT: a model is fine-tuned only from a model of its own policy."
    )

    assert _set_parent(client, family["G"], uuid4()).status_code == 404
    assert _set_parent(client, uuid4(), family["F"]).status_code == 404
    assert _nodes(client, seeded)["G"]["parent_model_id"] == str(family["H"])
