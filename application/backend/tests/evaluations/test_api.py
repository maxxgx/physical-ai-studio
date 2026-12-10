"""Scene sets, photos and evaluations over the REST API, on a migrated database (no runtime session)."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from api.dependencies import get_evaluation_runner, get_robot_simulation_service
from db.engine import get_async_db_session
from db.schema import EvaluationTrialDB
from exceptions import EvaluationError
from main import app
from repositories.evaluation_repo import EvaluationRepository
from runtime_session.registry import RuntimeSessionRegistry
from schemas.evaluation import (
    EvaluationCreate,
    EvaluationLabel,
    EvaluationModel,
    LabelWrite,
    Scene,
    SceneSetWrite,
    TrialScore,
)
from services.dataset_service import DatasetService
from services.evaluation_runner import EvaluationRunner
from services.evaluation_service import EvaluationService, scene_photo_dir
from services.model_service import ModelService
from settings import HotkeySettings, get_settings

if TYPE_CHECKING:
    from collections.abc import Iterator

    import httpx

    from .conftest import Seeded

SCENES: list[dict[str, Any]] = [
    {"id": "S1", "name": "Near left", "prompt": "Put the battery in the blue box"},
    {"id": "S2", "name": "Far right", "prompt": "Put the CPU in the green box", "objects": ["CPU"]},
]


@pytest.fixture
def client(db, db_factory) -> Iterator[TestClient]:
    async def session():
        async with db() as opened:
            yield opened

    runner = EvaluationRunner(RuntimeSessionRegistry(), db=db_factory)
    app.dependency_overrides[get_async_db_session] = session
    app.dependency_overrides[get_evaluation_runner] = lambda: runner
    app.dependency_overrides[get_robot_simulation_service] = lambda: None  # no session: never asked
    yield TestClient(app)
    app.dependency_overrides.clear()


def _png(color: tuple[int, int, int] = (200, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), color, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def _scene_set(client: TestClient, seeded: Seeded) -> dict:
    response = client.post(f"/api/projects/{seeded.project_id}/scene-sets", json={"name": "Spots", "scenes": SCENES})
    assert response.status_code == 201, response.text
    return response.json()


def _evaluation(client: TestClient, seeded: Seeded, scene_set: dict, **overrides: Any) -> httpx.Response:
    body = {
        "name": "Friday",
        "scene_set_id": scene_set["id"],
        "models": [{"model_id": str(model_id), "backend": "torch"} for model_id in seeded.model_ids],
        "trials_per_scene": 2,
        "order": "abba",
        "dataset_id": str(seeded.dataset_id),
        "environment_id": str(seeded.environment_id),
        "operator": "Max",
        **overrides,
    }
    return client.post(f"/api/projects/{seeded.project_id}/evaluations", json=body)


def test_scene_set_crud_keeps_photos_by_scene_id(client: TestClient, seeded: Seeded) -> None:
    base = f"/api/projects/{seeded.project_id}/scene-sets"
    created = _scene_set(client, seeded)
    assert [scene["id"] for scene in created["scenes"]] == ["S1", "S2"]
    assert created["scenes"][1]["objects"] == ["CPU"]
    assert client.get(base).json()[0]["id"] == created["id"]
    # Another project does not see it.
    assert client.get(f"/api/projects/{seeded.other_project_id}/scene-sets/{created['id']}").status_code == 404

    uploaded = client.put(f"{base}/{created['id']}/scenes/S1/photo", files={"photo": ("s1.png", _png(), "image/png")})
    assert uploaded.status_code == 200, uploaded.text
    photo = uploaded.json()["scenes"][0]["photo"]
    assert photo.endswith(".png")
    served = client.get(f"/api/projects/{seeded.project_id}/scene-photos/{photo}")
    assert served.status_code == 200
    assert served.content == _png()

    # A client cannot point a scene at a file the project does not store; an edit keeps the stored photo, by id.
    missing = [{**SCENES[0], "photo": "0" * 32 + ".jpg"}]
    refused = client.put(f"{base}/{created['id']}", json={"name": "Spots v2", "scenes": missing})
    assert (refused.status_code, refused.json()["error_code"]) == (400, "photo_not_found")
    edited = [{**SCENES[1], "prompt": "Put the CPU in the black box"}, SCENES[0]]
    updated = client.put(f"{base}/{created['id']}", json={"name": "Spots v2", "scenes": edited}).json()
    assert updated["name"] == "Spots v2"
    assert [(scene["id"], scene["photo"]) for scene in updated["scenes"]] == [("S2", None), ("S1", photo)]

    # Replacing the photo removes the old file, which nothing shows any more.
    replaced = client.put(
        f"{base}/{created['id']}/scenes/S1/photo", files={"photo": ("s1.png", _png((1, 2, 3)), "image/png")}
    ).json()
    assert replaced["scenes"][1]["photo"] != photo
    assert client.get(f"/api/projects/{seeded.project_id}/scene-photos/{photo}").status_code == 404

    cleared = client.delete(f"{base}/{created['id']}/scenes/S1/photo").json()
    assert cleared["scenes"][1]["photo"] is None
    assert client.delete(f"{base}/{created['id']}").status_code == 204
    assert client.get(f"{base}/{created['id']}").status_code == 404


def test_photos_must_be_images_and_scene_ids_unique(client: TestClient, seeded: Seeded) -> None:
    base = f"/api/projects/{seeded.project_id}/scene-sets"
    created = _scene_set(client, seeded)
    not_an_image = {"photo": ("x.png", b"not an image", "image/png")}
    bad = client.put(f"{base}/{created['id']}/scenes/S1/photo", files=not_an_image)
    assert bad.status_code == 400
    assert bad.json()["error_code"] == "photo_invalid"
    assert client.put(f"{base}/{created['id']}/scenes/S9/photo", files={"photo": ("x.png", _png())}).status_code == 404
    assert client.get(f"/api/projects/{seeded.project_id}/scene-photos/..%2Fdata").status_code == 404
    duplicate = client.post(base, json={"name": "Twice", "scenes": [SCENES[0], SCENES[0]]})
    assert duplicate.status_code == 400
    # The prototype's expected box is refused, not dropped unnoticed.
    legacy = client.post(base, json={"name": "Old", "scenes": [{**SCENES[0], "expected": "blue box"}]})
    assert legacy.status_code == 400
    assert "expected" in legacy.text


def test_create_an_evaluation_with_its_schedule_and_read_it_back(client: TestClient, seeded: Seeded) -> None:
    scene_set = _scene_set(client, seeded)
    response = _evaluation(client, seeded, scene_set)
    assert response.status_code == 201, response.text
    evaluation = response.json()
    f, h = (str(model_id) for model_id in seeded.model_ids)
    assert [model["name"] for model in evaluation["models"]] == ["F", "H"]
    assert evaluation["status"] == "planned"
    # Without labels, an evaluation still has Timeout: the time limit ends a trial as Fail with it.
    assert [(label["name"], label["builtin"], label["key"]) for label in evaluation["labels"]] == [
        ("Timeout", "timeout", None)
    ]
    execution = {
        "mode": "sync",
        "request_threshold": 0.5,
        "execution_horizon": None,
        "max_guidance_weight": 5.0,
        "initial_latency_s": None,
    }
    assert evaluation["control"] == {"hz": 30.0, "execution": execution, "grace_s": 3.0}
    assert evaluation["time_limit_s"] == 60
    trials = evaluation["trials"]
    assert [(t["index"], t["scene_id"], t["model_id"]) for t in trials] == [
        (0, "S1", f),
        (1, "S1", h),
        (2, "S1", h),
        (3, "S1", f),
        (4, "S2", f),
        (5, "S2", h),
        (6, "S2", h),
        (7, "S2", f),
    ]
    assert trials[4]["prompt"] == "Put the CPU in the green box"
    assert (evaluation["n_trials"], evaluation["n_scored"]) == (8, 0)
    assert (evaluation["current_trial"], evaluation["next_trial"]) == (None, 0)

    base = f"/api/projects/{seeded.project_id}/evaluations"
    listed = client.get(base).json()
    assert [(e["id"], e["n_trials"]) for e in listed] == [(evaluation["id"], 8)]
    assert "trials" not in listed[0]
    assert client.get(f"{base}/{evaluation['id']}").json() == evaluation

    # The evaluation keeps the scenes it was created with.
    client.put(f"/api/projects/{seeded.project_id}/scene-sets/{scene_set['id']}", json={"name": "x", "scenes": []})
    assert client.get(f"{base}/{evaluation['id']}").json()["scenes"][0]["prompt"] == SCENES[0]["prompt"]

    patched = client.patch(f"{base}/{evaluation['id']}", json={"notes": "fingers v2", "status": "finished"}).json()
    assert (patched["notes"], patched["status"], patched["operator"]) == ("fingers v2", "finished", "Max")
    assert patched["finished_at"] is not None
    assert client.delete(f"{base}/{evaluation['id']}").status_code == 204
    assert client.get(base).json() == []


def test_an_evaluation_needs_valid_models_dataset_and_scenes(client: TestClient, seeded: Seeded) -> None:
    scene_set = _scene_set(client, seeded)
    openvino = [{"model_id": str(seeded.model_ids[0]), "backend": "openvino"}]
    missing_export = _evaluation(client, seeded, scene_set, models=openvino)
    assert missing_export.status_code == 400
    assert missing_export.json()["error_code"] == "model_export_missing"
    twice = [{"model_id": str(seeded.model_ids[0]), "backend": "torch"}] * 2
    assert _evaluation(client, seeded, scene_set, models=twice).status_code == 400
    for labels in (
        [{"name": "Slip"}, {"name": "slip"}],  # names are unique, case aside
        [{"name": "Slip", "key": "d"}, {"name": "Regrasp", "key": "D"}],  # so are keys
        [{"name": "Slip", "key": "s"}],  # S and F score the trial
        [{"name": "Slip", "key": "F"}],
        [{"name": "Slip", "key": "e"}],  # E, N, R and C are the run screen's too
        [{"name": "Slip", "key": "N"}],
        [{"name": "Slip", "key": "r"}],
        [{"name": "Slip", "key": "c"}],
        [{"name": "Slip", "key": "Space"}],
        [{"name": "  "}],  # a name is required
    ):
        assert _evaluation(client, seeded, scene_set, labels=labels).status_code == 400, labels
    assert _evaluation(client, seeded, scene_set, dataset_id=str(seeded.model_ids[0])).status_code == 404
    assert _evaluation(client, seeded, scene_set, environment_id=str(seeded.model_ids[0])).status_code == 404
    empty = client.post(f"/api/projects/{seeded.project_id}/scene-sets", json={"name": "Empty"}).json()
    assert _evaluation(client, seeded, empty).json()["error_code"] == "no_scenes"


def test_scoring_needs_a_trial_that_ran_and_the_evaluations_own_labels(client: TestClient, seeded: Seeded) -> None:
    evaluation = _evaluation(client, seeded, _scene_set(client, seeded)).json()
    trials = f"/api/projects/{seeded.project_id}/evaluations/{evaluation['id']}/trials"
    assert client.post(f"{trials}/0/result", json={"result": "success", "attempt": 1}).json()["error_code"] == (
        "trial_not_run"
    )
    assert client.post(f"{trials}/0/result", json={"result": "success"}).status_code == 400  # attempt required
    assert client.post(f"{trials}/0/result", json={"result": "great", "attempt": 1}).status_code == 400
    assert client.post(f"{trials}/0/result", json={"result": "aborted", "attempt": 1}).status_code == 400
    other = "00000000-0000-0000-0000-000000000001"
    unknown = client.post(f"{trials}/0/result", json={"result": "fail", "attempt": 1, "label_ids": [other]})
    assert unknown.json()["error_code"] == "unknown_label"
    assert client.post(f"{trials}/99/result", json={"result": "success", "attempt": 1}).status_code == 404
    assert client.post(f"{trials}/0/abort", json={"attempt": 1}).json()["error_code"] == "trial_not_running"
    assert client.post(f"{trials}/0/reset", json={"attempt": 1}).json()["error_code"] == "trial_not_running"
    assert client.patch(f"{trials}/0", json={"attempt": 1, "notes": "early"}).json()["error_code"] == "trial_not_run"
    # A stale client sending the prototype's fields is told so, not silently ignored.
    assert client.patch(f"{trials}/0", json={"attempt": 1, "label_ids": []}).status_code == 400
    assert _evaluation(client, seeded, _scene_set(client, seeded), outcomes=[{"name": "x"}]).status_code == 400
    assert client.post(f"{trials}/0/stop").json()["error_code"] == "trial_not_running"
    started = client.post(
        f"{trials}/0/start",
        json={"session_id": "gone", "attempt": 0, "request_id": "start-0001", "prepare_token": "x"},
    )
    assert started.status_code == 404


async def test_only_the_time_limit_puts_timeout_on_a_trial(client: TestClient, db, seeded: Seeded) -> None:
    """Timeout is built in: the operator may take it off a timed-out trial and put it back, never add it elsewhere."""
    evaluation = _evaluation(client, seeded, _scene_set(client, seeded), labels=[{"name": "Slip"}]).json()
    slip, timeout = (label["id"] for label in evaluation["labels"])
    trials = f"/api/projects/{seeded.project_id}/evaluations/{evaluation['id']}/trials"
    async with db() as session:
        for index, ended_by in ((0, "operator"), (1, "time_limit"), (2, None)):
            await session.execute(
                update(EvaluationTrialDB)
                .where(EvaluationTrialDB.evaluation_id == evaluation["id"], EvaluationTrialDB.position == index)
                .values(
                    status="stopped" if ended_by else "running",
                    attempt=1,
                    ended_by=ended_by,
                    ended_at=datetime(2026, 12, 8, 9, index, tzinfo=UTC) if ended_by else None,
                )
            )
        await session.commit()

    # The operator stopped trial 0: Success (or Fail) with Timeout is refused, by any of the three ways to send it.
    for body in (
        {"result": "success", "attempt": 1, "add_label_ids": [timeout]},
        {"result": "fail", "attempt": 1, "label_ids": [slip, timeout]},
    ):
        refused = client.post(f"{trials}/0/result", json=body)
        assert (refused.status_code, refused.json()["error_code"]) == (400, "timeout_label_builtin"), refused.text
    tapped = client.patch(f"{trials}/0", json={"attempt": 1, "add_label_ids": [timeout]})
    assert (tapped.status_code, tapped.json()["error_code"]) == (400, "timeout_label_builtin")
    # Nothing of a refused request applied: the trial is still stopped, unscored, without labels.
    scored = client.post(f"{trials}/0/result", json={"result": "success", "attempt": 1, "add_label_ids": [slip]})
    assert scored.status_code == 200, scored.text
    assert (scored.json()["result"], scored.json()["label_ids"]) == ("success", [slip])
    # A running trial cannot be tapped with it either: no time limit has ended it.
    running = client.patch(f"{trials}/2", json={"attempt": 1, "add_label_ids": [timeout]})
    assert running.json()["error_code"] == "timeout_label_builtin"
    async with db() as session:  # trial 2 ends unrun, so trial 1 is the latest result, open to corrections
        await session.execute(
            update(EvaluationTrialDB)
            .where(EvaluationTrialDB.evaluation_id == evaluation["id"], EvaluationTrialDB.position == 2)
            .values(status="pending", attempt=0)
        )
        await session.commit()

    # Trial 1 ran out of time: Timeout can be taken off (a correction) and put back.
    timed = client.post(f"{trials}/1/result", json={"result": "fail", "attempt": 1, "add_label_ids": [timeout]})
    assert timed.json()["label_ids"] == [timeout], timed.text
    removed = client.post(f"{trials}/1/result", json={"result": "success", "attempt": 1, "label_ids": []})
    assert (removed.json()["result"], removed.json()["label_ids"]) == ("success", [])
    # Not on a Success, though: a Success never carries Timeout.
    clash = client.patch(f"{trials}/1", json={"attempt": 1, "add_label_ids": [timeout]})
    assert (clash.status_code, clash.json()["error_code"]) == (400, "timeout_success")
    back = client.post(f"{trials}/1/result", json={"result": "fail", "attempt": 1, "add_label_ids": [timeout]})
    assert back.json()["label_ids"] == [timeout], back.text


async def test_timeout_is_refused_when_the_trial_was_not_timed_out_by_the_time_of_the_write(
    db_factory, seeded: Seeded
) -> None:
    """The check holds at the write too: a caller holding a stale trial that said "time limit" is refused."""
    async with db_factory() as db:
        service = EvaluationService(db)
        scene_set = await service.create_scene_set(
            seeded.project_id, SceneSetWrite(name="Spots", scenes=[Scene(id="S1", name="Near", prompt="Pick")])
        )
        evaluation = await service.create_evaluation(
            seeded.project_id,
            EvaluationCreate(
                name="Friday",
                scene_set_id=scene_set.id,
                models=[EvaluationModel(model_id=seeded.model_ids[0], backend="torch")],
                dataset_id=seeded.dataset_id,
            ),
            ModelService(db),
            DatasetService(db),
        )
        await db.execute(
            update(EvaluationTrialDB)
            .where(EvaluationTrialDB.evaluation_id == str(evaluation.id), EvaluationTrialDB.position == 0)
            .values(status="stopped", attempt=1, ended_by="operator")
        )
        await db.commit()
        timeout = evaluation.labels[-1].id
        stale = evaluation.trials[0].model_copy(update={"status": "stopped", "attempt": 1, "ended_by": "time_limit"})
        with pytest.raises(EvaluationError) as refused:
            await service.trial_scored(
                seeded.project_id, evaluation, stale, TrialScore(result="fail", attempt=1, add_label_ids=[timeout])
            )
        assert refused.value.error_code == "timeout_label_builtin"
        trial = (await service.get_evaluation(seeded.project_id, evaluation.id)).trials[0]
        assert (trial.status, trial.result, trial.label_ids) == ("stopped", None, [])


def test_labels_belong_to_each_evaluation_and_are_suggested_from_earlier_ones(
    client: TestClient, seeded: Seeded
) -> None:
    scene_set = _scene_set(client, seeded)
    base = f"/api/projects/{seeded.project_id}/evaluations"
    assert client.get(f"{base}/label-suggestions").json() == []

    first = _evaluation(
        client, seeded, scene_set, labels=[{"name": "Slip", "key": "D"}, {"name": "Regrasp", "color": "teal"}]
    ).json()
    slip, regrasp, timeout = first["labels"]
    assert (slip["name"], slip["key"], slip["color"]) == ("Slip", "d", "blue")  # keys read lowercase
    assert (regrasp["color"], regrasp["key"]) == ("teal", None)
    assert (timeout["name"], timeout["builtin"]) == ("Timeout", "timeout")

    # A second evaluation takes copies: renaming its Slip leaves the first evaluation's alone.
    second = _evaluation(client, seeded, scene_set, labels=[{"name": "Slip"}, {"name": "timeout"}]).json()
    assert [(label["name"], label["builtin"]) for label in second["labels"]] == [
        ("Slip", None),
        ("timeout", "timeout"),  # named like Timeout: it is the evaluation's Timeout, not a second one
    ]
    assert second["labels"][0]["id"] != slip["id"]
    renamed = client.patch(f"{base}/{second['id']}/labels/{second['labels'][0]['id']}", json={"name": "Slipped"})
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "Slipped"
    assert client.get(f"{base}/{first['id']}").json()["labels"][0]["name"] == "Slip"

    # Suggestions: one per name, case aside, as the latest evaluation has it; how many evaluations use it.
    suggestions = client.get(f"{base}/label-suggestions").json()
    assert [(s["name"], s["evaluations"]) for s in suggestions] == [
        ("Slipped", 1),
        ("timeout", 2),
        ("Slip", 1),
        ("Regrasp", 1),
    ]
    assert client.get(f"/api/projects/{seeded.other_project_id}/evaluations/label-suggestions").json() == []

    # Labels added later, and what an evaluation refuses.
    added = client.post(f"{base}/{first['id']}/labels", json={"name": "Collision", "key": "x"})
    assert added.status_code == 201, added.text
    assert added.json()["builtin"] is None
    assert client.post(f"{base}/{first['id']}/labels", json={"name": "slip"}).json()["error_code"] == "label_exists"
    taken = client.post(f"{base}/{first['id']}/labels", json={"name": "Bump", "key": "D"})
    assert taken.json()["error_code"] == "label_key_taken"
    cleared = client.patch(f"{base}/{first['id']}/labels/{slip['id']}", json={"key": None})
    assert cleared.json()["key"] is None
    assert client.patch(f"{base}/{first['id']}/labels/{second['labels'][0]['id']}", json={}).status_code == 404
    assert [label["name"] for label in client.get(f"{base}/{first['id']}").json()["labels"]] == [
        "Slip",
        "Regrasp",
        "Timeout",
        "Collision",
    ]


def test_results_of_a_fresh_evaluation_are_empty_cells(client: TestClient, seeded: Seeded) -> None:
    evaluation = _evaluation(client, seeded, _scene_set(client, seeded)).json()
    results = client.get(f"/api/projects/{seeded.project_id}/evaluations/{evaluation['id']}/results").json()
    assert len(results["cells"]) == 4
    assert {(c["n"], c["planned"], c["success_rate"], c["ci_low"]) for c in results["cells"]} == {(0, 2, None, None)}
    assert [(m["name"], m["planned"]) for m in results["models"]] == [("F", 4), ("H", 4)]


def test_photos_live_under_the_project(seeded: Seeded) -> None:
    assert scene_photo_dir(seeded.project_id).name == str(seeded.project_id)


def test_a_draft_photo_and_start_are_saved_with_the_scene_set_and_kept_until_then(
    client: TestClient, seeded: Seeded
) -> None:
    base = f"/api/projects/{seeded.project_id}/scene-sets"
    # Taking a photo needs a live session; nothing is saved without one.
    capture = {"session_id": "gone", "camera_key": "overview"}
    assert client.post(f"/api/projects/{seeded.project_id}/scene-photos/capture", json=capture).status_code == 404
    assert client.get(base).json() == []

    draft = EvaluationService.store_draft_photo(seeded.project_id, _png())
    # Another scene set's edit does not remove the draft photo the editor still shows.
    _scene_set(client, seeded)
    assert client.get(f"/api/projects/{seeded.project_id}/scene-photos/{draft}").status_code == 200

    start = {"joints": {"shoulder_pan.pos": 12.5}, "sim_seed": 900004, "sim_objects": None}
    scene = {**SCENES[0], "photo": draft, "start": start}
    created = client.post(base, json={"name": "Drafted", "scenes": [scene]})
    assert created.status_code == 201, created.text
    saved = created.json()["scenes"][0]
    assert (saved["photo"], saved["start"]["joints"], saved["start"]["sim_seed"]) == (
        draft,
        {"shoulder_pan.pos": 12.5},
        900004,
    )
    # An edit that leaves them out keeps them.
    kept = client.put(f"{base}/{created.json()['id']}", json={"name": "Drafted", "scenes": [SCENES[0]]}).json()
    assert (kept["scenes"][0]["photo"], kept["scenes"][0]["start"]["sim_seed"]) == (draft, 900004)


def test_a_photo_keeps_the_camera_it_was_taken_with(client: TestClient, seeded: Seeded) -> None:
    base = f"/api/projects/{seeded.project_id}/scene-sets"
    draft = EvaluationService.store_draft_photo(seeded.project_id, _png())
    wrist = EvaluationService.store_draft_photo(seeded.project_id, _png((9, 9, 9)))
    frames = {"overhead": draft, "useful_left": wrist}
    # A camera frame the project does not store is refused like the photo itself.
    missing = {**SCENES[0], "photo": draft, "photo_camera": "overhead", "camera_photos": {"x": "f" * 32 + ".jpg"}}
    assert client.post(base, json={"name": "Cams", "scenes": [missing]}).json()["error_code"] == "photo_not_found"
    scene = {**SCENES[0], "photo": draft, "photo_camera": "overhead", "camera_photos": frames}
    created = client.post(base, json={"name": "Cams", "scenes": [scene, SCENES[1]]})
    assert created.status_code == 201, created.text
    scene_set = created.json()
    assert [s["photo_camera"] for s in scene_set["scenes"]] == ["overhead", None]
    assert scene_set["scenes"][0]["camera_photos"] == frames

    # Left out with the photo, the stored camera stays; a new photo brings its own (none here).
    sets = f"{base}/{scene_set['id']}"
    kept = client.put(sets, json={"name": "Cams", "scenes": SCENES}).json()
    assert (kept["scenes"][0]["photo_camera"], kept["scenes"][0]["camera_photos"]) == ("overhead", frames)
    evaluation = _evaluation(client, seeded, kept)
    assert evaluation.status_code == 201, evaluation.text
    assert evaluation.json()["scenes"][0]["camera_photos"] == frames  # the evaluation's copy has them too

    other = EvaluationService.store_draft_photo(seeded.project_id, _png((1, 2, 3)))
    retaken = client.put(sets, json={"name": "Cams", "scenes": [{**SCENES[0], "photo": other}, SCENES[1]]}).json()
    assert (retaken["scenes"][0]["photo"], retaken["scenes"][0]["photo_camera"]) == (other, None)
    assert retaken["scenes"][0]["camera_photos"] is None
    # The evaluation still shows the old frames, so they stay.
    photos = f"/api/projects/{seeded.project_id}/scene-photos"
    assert client.get(f"{photos}/{wrist}").status_code == 200

    # An uploaded photo has no camera; removing the photo removes its camera.
    with_camera = client.put(
        sets, json={"name": "Cams", "scenes": [{**SCENES[0], "photo": draft, "photo_camera": "overhead"}, SCENES[1]]}
    ).json()
    assert with_camera["scenes"][0]["photo_camera"] == "overhead"
    uploaded = client.put(f"{sets}/scenes/S1/photo", files={"photo": ("a.png", _png(), "image/png")}).json()
    assert uploaded["scenes"][0]["photo_camera"] is None
    client.put(sets, json={"name": "Cams", "scenes": [{**SCENES[0], "photo": draft, "photo_camera": "overhead"}]})
    cleared = client.delete(f"{sets}/scenes/S1/photo").json()
    assert (cleared["scenes"][0]["photo"], cleared["scenes"][0]["photo_camera"]) == (None, None)


def test_label_writes_check_limits_hotkeys_and_change_only_what_is_sent(client: TestClient, seeded: Seeded) -> None:
    scene_set = _scene_set(client, seeded)
    base = f"/api/projects/{seeded.project_id}/evaluations"
    too_many = [{"name": f"L{i}"} for i in range(32)]  # with Timeout, 33
    assert _evaluation(client, seeded, scene_set, labels=too_many).json()["error_code"] == "too_many_labels"
    evaluation = _evaluation(client, seeded, scene_set, labels=too_many[:31]).json()
    assert len(evaluation["labels"]) == 32
    full = client.post(f"{base}/{evaluation['id']}/labels", json={"name": "One more"})
    assert full.json()["error_code"] == "too_many_labels"

    label = evaluation["labels"][0]
    client.patch(f"{base}/{evaluation['id']}/labels/{label['id']}", json={"key": "d", "color": "red"})
    renamed = client.patch(f"{base}/{evaluation['id']}/labels/{label['id']}", json={"name": "Slip"}).json()
    assert (renamed["name"], renamed["key"], renamed["color"]) == ("Slip", "d", "red")

    # A key Studio's settings bind to an action is refused on every write path.
    settings = get_settings()
    settings.hotkeys = HotkeySettings(bindings={"evaluation.start_trial": "G"})
    with patch("services.evaluation_service.get_settings", return_value=settings):
        taken = client.patch(f"{base}/{evaluation['id']}/labels/{label['id']}", json={"key": "g"})
        assert taken.json()["error_code"] == "label_key_taken"
        assert _evaluation(client, seeded, scene_set, labels=[{"name": "A", "key": "g"}]).status_code == 400


async def test_the_database_refuses_a_second_label_of_the_same_name_or_key(db, seeded: Seeded) -> None:
    """What two concurrent requests that both passed the service's checks would write."""
    async with db() as session:
        service = EvaluationService(session)
        scene_set = await service.create_scene_set(
            seeded.project_id, SceneSetWrite(name="Spots", scenes=[Scene(id="S1", name="Near", prompt="pick")])
        )
        create = EvaluationCreate(
            name="Friday",
            scene_set_id=scene_set.id,
            models=[EvaluationModel(model_id=seeded.model_ids[0], backend="torch")],
            dataset_id=seeded.dataset_id,
            labels=[LabelWrite(name="Slip", key="d")],
        )
        evaluation = await service.create_evaluation(
            seeded.project_id, create, ModelService(session), DatasetService(session)
        )
        repo = EvaluationRepository(session, seeded.project_id)
        for twin in (
            EvaluationLabel(id=uuid4(), name=" SLIP ", color="red"),
            EvaluationLabel(id=uuid4(), name="Other", color="red", key="d"),
        ):
            with pytest.raises(IntegrityError):
                await repo.add_label(evaluation.id, twin)
        assert [label.name for label in (await service.get_evaluation(seeded.project_id, evaluation.id)).labels] == [
            "Slip",
            "Timeout",
        ]
