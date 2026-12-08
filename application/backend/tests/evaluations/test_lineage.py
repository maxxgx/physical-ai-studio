"""The project's lineage over the REST API: parents, training data, data mix, one evaluation's scores; Set parent."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from db.engine import get_async_db_session
from db.schema import DatasetDB, EvaluationDB, EvaluationTrialDB, JobDB, ModelDB, SnapshotDB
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


def _nodes(client: TestClient, seeded: Seeded) -> dict[str, dict]:
    response = client.get(f"/api/projects/{seeded.project_id}/models/lineage")
    assert response.status_code == 200, response.text
    return {node["name"]: node for node in response.json()["nodes"]}


def test_the_lineage_has_every_model_with_its_parent_training_data_and_data_mix(client, seeded, family) -> None:
    response = client.get(f"/api/projects/{seeded.project_id}/models/lineage")
    assert response.status_code == 200, response.text
    assert response.json()["scene_sets"] == []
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


async def test_a_model_from_models_import_dir_is_an_import_without_steps(client, db, seeded, family) -> None:
    """``models import-dir`` records a completed job with a placeholder ``max_steps`` of 100: not a training."""
    from schemas.dataset import Dataset
    from services.job_service import JobService
    from services.model_import_service import ModelImportService
    from services.model_service import ModelService

    async def persist(job, model):
        async with db() as session:
            saved = await JobService(session).create_job(job)
            return await ModelService(session).create_model(model.model_copy(update={"train_job_id": saved.id}))

    async def no_lookup(_dataset_id):
        raise AssertionError("not asked")

    dataset = Dataset(
        id=seeded.dataset_id,
        name="Evals",
        default_task="",
        project_id=seeded.project_id,
        environment_id=seeded.environment_id,
    )
    model_dir = get_settings().models_dir / str(uuid4())
    write_export(model_dir)
    imported = await ModelImportService(get_dataset=no_lookup, persist_import=persist)._finalize_import(
        model_dir=model_dir,
        dataset=dataset,
        model_name="Old import",
        policy="act",
        base_model_id=family["F"],
        version=1,
    )
    assert imported.train_job_id is not None  # the placeholder job exists

    node = _nodes(client, seeded)["Old import"]
    assert (node["trained_in_studio"], node["train_steps"]) == (False, None)
    assert node["parent_model_id"] == str(family["F"])


async def test_a_linked_dataset_with_nothing_recorded_has_no_episodes_not_an_unknown_mix(client, db, seeded) -> None:
    """Imports usually point at a dataset nothing was recorded in: 0 episodes, told apart from an unreadable mix."""
    empty = {"total": 0, "sim_teleop": 0, "real_teleop": 0, "model": 0, "unknown": 0, "source": "dataset"}
    root = get_settings().datasets_dir / str(seeded.dataset_id)
    assert root.is_dir() and not (root / "meta").exists()  # the seeded dataset: its folder made, nothing recorded
    assert _nodes(client, seeded)["F"]["data_mix"] == empty
    root.rmdir()  # never recorded into: Studio has not even made its folder
    nodes = _nodes(client, seeded)
    assert nodes["F"]["data_mix"] == empty
    assert nodes["F"]["dataset_name"] == "Evals"
    # A model linked to no dataset has no mix at all.
    async with db() as session:
        await session.execute(update(ModelDB).where(ModelDB.name == "H").values(dataset_id=None))
        await session.commit()
    assert _nodes(client, seeded)["H"]["data_mix"] is None


@pytest.mark.parametrize("broken", ["dangling info.json", "dangling meta", "meta not listable", "meta is a file"])
def test_metadata_there_but_unreadable_is_an_unknown_mix_not_an_empty_dataset(client, seeded, broken) -> None:
    root = get_settings().datasets_dir / str(seeded.dataset_id)
    meta = root / "meta"
    if broken == "dangling info.json":
        meta.mkdir()
        (meta / "info.json").symlink_to(root / "gone.json")
    elif broken == "dangling meta":
        meta.symlink_to(root / "gone")
    elif broken == "meta not listable":
        _info(root, 3)
        meta.chmod(0o000)
    else:
        meta.write_text("not a folder")
    try:
        assert _nodes(client, seeded)["F"]["data_mix"] is None
    finally:
        if broken == "meta not listable":
            meta.chmod(0o755)


@pytest.mark.parametrize("info", [{"total_episodes": None}, {"total_episodes": "lots"}, {"total_episodes": -3}])
def test_bad_metadata_costs_that_node_its_data_mix_not_the_tree(client, seeded, family, info) -> None:
    (get_settings().datasets_dir / str(seeded.dataset_id) / "meta" / "info.json").write_text(json.dumps(info))
    nodes = _nodes(client, seeded)
    assert set(nodes) == {"F", "H", "G", "K"}
    assert nodes["F"]["data_mix"] is None  # counted over the dataset: no mix
    assert nodes["H"]["data_mix"]["total"] == 2  # its snapshot is fine


async def test_reciprocal_parent_edits_at_once_leave_no_cycle(db, seeded, family, monkeypatch) -> None:
    """Two sessions on the file-backed database set K's parent to G and G's parent to K at the same time.

    Each check is held open long enough for the other to run: without the write lock taken first, both pass the
    cycle check against the old graph and together close a loop.
    """
    from exceptions import InvalidModelParentError
    from services.model_lineage import ModelLineageService

    original = ModelLineageService._check_parent

    async def slow_check(self, model, parent_id):
        await original(self, model, parent_id)
        await asyncio.sleep(0.3)

    monkeypatch.setattr(ModelLineageService, "_check_parent", slow_check)

    async def set_parent(child: str, parent: str) -> str:
        async with db() as session:
            try:
                await ModelLineageService(session).set_parent(family[child], family[parent])
            except InvalidModelParentError:
                return "refused"
            return "set"

    outcomes = await asyncio.gather(set_parent("K", "G"), set_parent("G", "K"))
    assert sorted(outcomes) == ["refused", "set"]

    async with db() as session:
        parents = dict((await session.execute(select(ModelDB.id, ModelDB.parent_model_id))).all())
    for start in parents:
        seen, current = set(), start
        while current is not None:
            assert current not in seen, "the stored lineage has a cycle"
            seen.add(current)
            current = parents.get(current)


def _lineage(client, seeded, **params: Any) -> dict:
    response = client.get(f"/api/projects/{seeded.project_id}/models/lineage", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _named(body: dict) -> dict[str, dict]:
    return {node["name"]: node for node in body["nodes"]}


async def _score(db, evaluation: dict, wins: dict[str, int], family, *, when: datetime) -> None:
    """Score the evaluation's trials: ``wins[name]`` successes for each model, the rest fails."""
    async with db() as session:
        for name, model_id in family.items():
            mine = [t for t in evaluation["trials"] if t["model_id"] == str(model_id)]
            for position, trial in enumerate(mine):
                result = "success" if position < wins.get(name, 0) else "fail"
                await session.execute(
                    update(EvaluationTrialDB)
                    .where(
                        EvaluationTrialDB.evaluation_id == evaluation["id"],
                        EvaluationTrialDB.position == trial["index"],
                    )
                    .values(status="scored", result=result)
                )
        finished = all(t["model_id"] in {str(m) for m in family.values()} for t in evaluation["trials"])
        await session.execute(
            update(EvaluationDB)
            .where(EvaluationDB.id == evaluation["id"])
            .values(started_at=when, status="finished" if finished else "running")
        )
        await session.commit()


async def test_scores_are_the_latest_evaluation_on_the_selected_set(client, db, seeded, family) -> None:
    spots, shelf = (
        _scene_set(client, seeded),
        client.post(
            f"/api/projects/{seeded.project_id}/scene-sets",
            json={"name": "Shelf", "scenes": [{"id": "A", "name": "A", "prompt": "Put it on the shelf"}]},
        ).json(),
    )
    pair = [{"model_id": str(family[name]), "backend": "torch"} for name in ("F", "H")]
    monday = _evaluation(client, seeded, spots, name="Monday", models=pair).json()
    friday = _evaluation(client, seeded, spots, name="Friday", models=pair).json()
    shelf_run = _evaluation(client, seeded, shelf, name="Shelf run", models=pair[:1]).json()
    await _score(
        db, monday, {"F": 4, "H": 0}, {"F": family["F"], "H": family["H"]}, when=datetime(2026, 12, 7, tzinfo=UTC)
    )
    await _score(
        db, friday, {"F": 1, "H": 3}, {"F": family["F"], "H": family["H"]}, when=datetime(2026, 12, 8, tzinfo=UTC)
    )
    await _score(db, shelf_run, {"F": 1}, {"F": family["F"]}, when=datetime(2026, 12, 6, tzinfo=UTC))

    body = _lineage(client, seeded, scene_set=spots["id"])
    assert body["selected_scene_set"] == spots["id"]
    assert [(s["key"], s["name"], s["evaluations"]) for s in body["scene_sets"]] == [
        (spots["id"], "Spots", 2),
        (shelf["id"], "Shelf", 1),
    ]
    nodes = _named(body)
    assert (nodes["F"]["score"]["evaluation_id"], nodes["F"]["score"]["successes"], nodes["F"]["score"]["n"]) == (
        friday["id"],
        1,
        4,
    )  # Friday's, never Monday's 4/4
    assert (nodes["H"]["score"]["successes"], nodes["H"]["score"]["planned"]) == (3, 4)
    assert nodes["H"]["score"]["finished"] is True
    assert nodes["G"]["score"] is None and nodes["K"]["score"] is None
    shelf_nodes = _named(_lineage(client, seeded, scene_set=shelf["id"]))
    assert shelf_nodes["F"]["score"]["evaluation_id"] == shelf_run["id"]
    assert shelf_nodes["H"]["score"] is None
    # Left out: the latest scored set.
    assert _lineage(client, seeded)["selected_scene_set"] == spots["id"]

    # A deleted scene set is still the key its evaluations are grouped by.
    assert client.delete(f"/api/projects/{seeded.project_id}/scene-sets/{spots['id']}").status_code == 204
    after = _lineage(client, seeded, scene_set=spots["id"])
    assert spots["id"] in [s["key"] for s in after["scene_sets"]]
    assert _named(after)["F"]["score"]["evaluation_id"] == friday["id"]


async def test_an_unfinished_run_still_counts_and_says_so(client, db, seeded, family) -> None:
    spots = _scene_set(client, seeded)
    run = _evaluation(client, seeded, spots, models=[{"model_id": str(family["F"]), "backend": "torch"}]).json()
    async with db() as session:
        first = run["trials"][0]
        await session.execute(
            update(EvaluationTrialDB)
            .where(EvaluationTrialDB.evaluation_id == run["id"], EvaluationTrialDB.position == first["index"])
            .values(status="scored", result="success")
        )
        await session.commit()
    score = _named(_lineage(client, seeded, scene_set=spots["id"]))["F"]["score"]
    assert (score["successes"], score["n"], score["planned"], score["finished"]) == (1, 1, 4, False)


async def test_trained_on_set_follows_the_recording_origin_and_survives_delete(client, db, seeded, family) -> None:
    spots = _scene_set(client, seeded)
    run = _evaluation(client, seeded, spots, models=[{"model_id": str(family["H"]), "backend": "torch"}]).json()
    await _score(db, run, {"H": 1}, {"H": family["H"]}, when=datetime(2026, 12, 8, tzinfo=UTC))
    recording = str(uuid4())
    async with db() as session:
        session.add(
            DatasetDB(
                id=recording,
                name="Eval · Spots · 2026-12-07 21.00",
                path="/nowhere",
                project_id=str(seeded.project_id),
                environment_id=str(seeded.environment_id),
                default_task="",
                kind="evaluation",
                origin={"evaluation_id": str(uuid4()), "scene_set_id": spots["id"], "evaluation_deleted": True},
            )
        )
        await session.flush()
        # r16_dagger: trained on the recordings of an evaluation since deleted (Keep recordings).
        await session.execute(
            update(ModelDB).where(ModelDB.id == str(family["H"])).values(dataset_id=recording, snapshot_id=None)
        )
        await session.commit()
    nodes = _named(_lineage(client, seeded, scene_set=spots["id"]))
    assert nodes["H"]["score"]["trained_on_set"] is True
    results = client.get(f"/api/projects/{seeded.project_id}/evaluations/{run['id']}/results").json()
    assert [m["trained_on_set"] for m in results["models"]] == [True]


async def test_confirming_a_base_never_records_a_parent(client, db, seeded, family) -> None:
    pi = await _add_model(db, seeded, "pi05 SPS", policy="pi05")
    act = family["F"]
    body = _lineage(client, seeded)
    assert body["bases"] == [{"id": "lerobot/pi05_base", "name": "pi05 base", "policy": "pi05"}]
    nodes = _named(body)
    assert nodes["pi05 SPS"]["ancestry"] == {
        "kind": "base",
        "base_id": "lerobot/pi05_base",
        "confirmed": False,
        "confirmed_at": None,
    }
    assert nodes["F"]["ancestry"] == {"kind": "unknown"}  # ACT trains from scratch
    assert nodes["H"]["ancestry"] == {"kind": "parent", "parent_model_id": str(act)}

    confirmed = client.put(f"/api/models/{pi}/base", json={"confirmed": True})
    assert confirmed.status_code == 200, confirmed.text
    node = confirmed.json()
    assert (node["parent_model_id"], node["ancestry"]["kind"], node["ancestry"]["confirmed"]) == (None, "base", True)
    assert node["ancestry"]["confirmed_at"] is not None
    async with db() as session:
        assert (await session.get(ModelDB, str(pi))).parent_model_id is None
    undone = client.put(f"/api/models/{pi}/base", json={"confirmed": False}).json()
    assert (undone["ancestry"]["confirmed"], undone["parent_model_id"]) == (False, None)

    refused = client.put(f"/api/models/{act}/base", json={"confirmed": True})
    assert (refused.status_code, refused.json()["error_code"]) == (400, "no_base_for_policy")
    other = await _add_model(db, seeded, "pi05 r16", policy="pi05")
    client.put(f"/api/models/{other}/base", json={"confirmed": True})
    assert client.put(f"/api/models/{other}/parent", json={"parent_model_id": str(pi)}).status_code == 200
    node = _named(_lineage(client, seeded))["pi05 r16"]
    assert node["ancestry"] == {"kind": "parent", "parent_model_id": str(pi)}  # a parent clears the confirmation
    has_parent = client.put(f"/api/models/{other}/base", json={"confirmed": True})
    assert (has_parent.status_code, has_parent.json()["error_code"]) == (409, "has_parent")
    client.put(f"/api/models/{other}/parent", json={"parent_model_id": None})
    assert _named(_lineage(client, seeded))["pi05 r16"]["ancestry"]["confirmed"] is False
