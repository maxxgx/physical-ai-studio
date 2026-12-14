"""Setup drafts, the one idempotent Start, Run again, and the scene-set rules that came with them."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from api.dependencies import get_evaluation_runner, get_robot_simulation_service, get_runtime_session_registry
from api.evaluations import _capture
from db.engine import get_async_db_session
from db.schema import DatasetDB, EvaluationDB, EvaluationDraftDB
from exceptions import EvaluationError
from main import app
from repositories.mappers import evaluation_mapper
from runtime_session.registry import RuntimeSessionRegistry
from schemas.evaluation import CapturePhoto, Scene, SceneStart
from schemas.evaluation_draft import EvaluationDraftBody
from services.evaluation_drafts import EvaluationDraftService
from services.evaluation_runner import EvaluationRunner
from services.evaluation_schedule import build_schedule
from services.evaluation_service import EvaluationService

from .test_api import SCENES, _png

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


def _set(client: TestClient, seeded: Seeded, scenes: list[dict] = SCENES) -> dict:
    response = client.post(f"/api/projects/{seeded.project_id}/scene-sets", json={"name": "Spots", "scenes": scenes})
    assert response.status_code == 201, response.text
    return response.json()


def _body(seeded: Seeded, scene_set: dict, **overrides: Any) -> dict:
    return {
        "models": [
            {"model_id": str(seeded.model_ids[0]), "backend": "torch", "device": "CPU"},
            {"model_id": str(seeded.model_ids[1]), "backend": "torch"},
        ],
        "device": "GPU",
        "scenes": {"source": "set", "scene_set_id": scene_set["id"]},
        "environment_id": str(seeded.environment_id),
        "trials_per_scene": 1,
        "order": "same",
        "time_limit_s": 45,
        "labels": [{"name": "Slip", "key": "d", "color": "teal"}],
        "control": {"hz": 15, "execution": {"mode": "sync", "request_threshold": 0.5}, "grace_s": 3},
        **overrides,
    }


def _put(client: TestClient, seeded: Seeded, body: dict, draft_id: UUID | None = None) -> Any:
    return client.put(f"/api/projects/{seeded.project_id}/evaluation-drafts/{draft_id or uuid4()}", json=body)


def _start(client: TestClient, seeded: Seeded, draft_id: str, body_hash: str | None = None) -> Any:
    """Start the draft as the client saw it last (its body hash), as the setup page does."""
    base = f"/api/projects/{seeded.project_id}/evaluation-drafts/{draft_id}"
    if body_hash is None:
        body_hash = client.get(base).json()["body_hash"]
    return client.post(f"{base}/start", json={"body_hash": body_hash})


async def _count(db, table, *where) -> int:
    async with db() as session:
        return await session.scalar(select(func.count()).select_from(table).where(*where))


def test_a_draft_saves_as_typed_and_names_its_problems_by_field(client, seeded) -> None:
    draft_id = uuid4()
    empty = _put(client, seeded, {}, draft_id)
    assert empty.status_code == 200, empty.text
    assert {(p["field"], p["code"]) for p in empty.json()["problems"]} == {
        ("models", "no_models"),
        ("scenes", "no_scenes"),
        ("environment_id", "no_environment"),
    }
    body = _body(
        seeded,
        _set(client, seeded),
        labels=[{"name": "Slip", "key": "d"}, {"name": "slip"}, {"name": "Bump", "key": "d"}, {"name": "timeout"}],
        models=[
            {"model_id": str(seeded.model_ids[0]), "backend": "onnx"},
            {"model_id": str(uuid4()), "backend": "torch"},
        ],
    )
    saved = _put(client, seeded, body, draft_id).json()
    assert saved["id"] == str(draft_id)
    assert {(p["field"], p["code"]) for p in saved["problems"]} == {
        ("models[0]", "model_export_missing"),
        ("models[1]", "model_not_found"),
        ("labels[1].name", "label_name_duplicate"),
        ("labels[2].key", "label_key_duplicate"),
        ("labels[3].name", "label_name_reserved"),
    }
    got = client.get(f"/api/projects/{seeded.project_id}/evaluation-drafts/{draft_id}")
    assert got.json()["body"]["labels"][1]["name"] == "slip"
    assert client.get(f"/api/projects/{seeded.other_project_id}/evaluation-drafts/{draft_id}").status_code == 404
    # A reserved run-screen key is refused at once.
    assert _put(client, seeded, {"labels": [{"name": "Edit", "key": "e"}]}).status_code == 400

    refused = _start(client, seeded, str(draft_id))
    assert (refused.status_code, refused.json()["error_code"]) == (400, "start_refused")
    assert ("labels[3].name", "label_name_reserved") in {(p["field"], p["code"]) for p in refused.json()["problems"]}


def test_five_models_are_refused_at_start(client, seeded) -> None:
    models = [{"model_id": str(uuid4()), "backend": "torch"} for _ in range(5)]
    draft = _put(client, seeded, _body(seeded, _set(client, seeded), models=models)).json()
    refused = _start(client, seeded, draft["id"])
    assert refused.status_code == 400
    assert ("models", "too_many_models") in {(p["field"], p["code"]) for p in refused.json()["problems"]}


async def test_start_makes_the_recording_and_the_evaluation_once(client, db, seeded) -> None:
    draft = _put(client, seeded, _body(seeded, _set(client, seeded))).json()
    assert draft["problems"] == []
    first = _start(client, seeded, draft["id"])
    assert first.status_code == 201, first.text
    again = _start(client, seeded, draft["id"])
    assert (again.status_code, again.json()["id"]) == (200, first.json()["id"])

    evaluation = first.json()
    assert (evaluation["draft_id"], evaluation["scene_set_name"], evaluation["order"]) == (draft["id"], "Spots", "same")
    assert [(m["device"], m["backend"]) for m in evaluation["models"]] == [("CPU", "torch"), ("GPU", "torch")]
    assert evaluation["after_trial"] == "hold"
    assert [label["name"] for label in evaluation["labels"]] == ["Slip", "Timeout"]
    recording = client.get(f"/api/dataset/{evaluation['dataset_id']}").json()
    assert (recording["kind"], recording["read_only"]) == ("evaluation", True)
    assert recording["origin"]["evaluation_id"] == evaluation["id"]
    assert recording["origin"]["scene_set_name"] == "Spots"
    assert recording["name"].startswith("Eval · Spots · ")
    assert await _count(db, DatasetDB, DatasetDB.kind == "evaluation") == 1

    stored = client.get(f"/api/projects/{seeded.project_id}/evaluation-drafts/{draft['id']}").json()
    assert stored["submitted_evaluation_id"] == evaluation["id"]
    edited = _put(client, seeded, _body(seeded, _set(client, seeded)), UUID(draft["id"]))
    assert (edited.status_code, edited.json()["error_code"]) == (409, "draft_submitted")


async def test_two_starts_at_once_make_one_evaluation_and_one_recording(db, seeded, client) -> None:
    body = EvaluationDraftBody.model_validate(_body(seeded, _set(client, seeded)))
    draft_id = uuid4()
    async with db() as session:
        await EvaluationDraftService(session).save(seeded.project_id, draft_id, body)

    async def start() -> tuple[UUID, bool]:
        async with db() as session:
            evaluation, created = await EvaluationDraftService(session).start(seeded.project_id, draft_id)
            return evaluation.id, created

    results = await asyncio.gather(start(), start())
    assert len({evaluation_id for evaluation_id, _ in results}) == 1
    assert sorted(created for _, created in results) == [False, True]
    assert await _count(db, EvaluationDB, EvaluationDB.draft_id == str(draft_id)) == 1
    assert await _count(db, DatasetDB, DatasetDB.kind == "evaluation") == 1


async def test_a_failure_after_the_recording_is_inserted_leaves_neither(db, seeded, client, monkeypatch) -> None:
    draft = _put(client, seeded, _body(seeded, _set(client, seeded))).json()

    def broken(_evaluation):
        raise RuntimeError("disk full")

    monkeypatch.setattr(evaluation_mapper.EvaluationMapper, "to_schema", staticmethod(broken))
    with pytest.raises(RuntimeError):
        async with db() as session:
            await EvaluationDraftService(session).start(seeded.project_id, UUID(draft["id"]))
    assert await _count(db, DatasetDB, DatasetDB.kind == "evaluation") == 0
    assert await _count(db, EvaluationDB) == 0
    async with db() as session:
        assert (await session.get(EvaluationDraftDB, draft["id"])).submitted_evaluation_id is None


def test_run_again_clones_the_run_and_reports_how_the_set_changed(client, seeded) -> None:
    scene_set = _set(client, seeded)
    draft = _put(client, seeded, _body(seeded, scene_set)).json()
    evaluation = _start(client, seeded, draft["id"]).json()
    url = f"/api/projects/{seeded.project_id}/evaluations/{evaluation['id']}/run-again"

    unchanged = client.post(url)
    assert unchanged.status_code == 201, unchanged.text
    clone = unchanged.json()
    assert clone["scene_set"] == {"changed": False, "as_run": 2, "now": 2}
    assert clone["id"] != draft["id"]
    body = clone["body"]
    assert body["scenes"] == {"source": "snapshot", "evaluation_id": evaluation["id"]}
    assert body["clone_of"] == evaluation["id"]
    assert [(m["backend"], m["device"] or body["device"]) for m in body["models"]] == [
        ("torch", "CPU"),
        ("torch", "GPU"),
    ]
    assert body["control"]["hz"] == 15
    assert (body["order"], body["time_limit_s"], body["environment_id"]) == ("same", 45, str(seeded.environment_id))
    assert [(label["name"], label["key"], label["color"]) for label in body["labels"]] == [("Slip", "d", "teal")]
    started = _start(client, seeded, clone["id"]).json()
    assert started["scenes"] == evaluation["scenes"]
    assert (started["clone_of"], started["scene_set_origin_id"]) == (evaluation["id"], scene_set["id"])

    # A pose-only edit of the set is a change.
    moved = [{**SCENES[0], "start": {"joints": {"shoulder_pan": 4.0}}}, SCENES[1]]
    sets = f"/api/projects/{seeded.project_id}/scene-sets/{scene_set['id']}"
    assert client.put(sets, json={"name": "Spots", "scenes": moved}).status_code == 200
    assert client.post(url).json()["scene_set"] == {"changed": True, "as_run": 2, "now": 2}
    assert client.put(sets, json={"name": "Spots", "scenes": SCENES[:1]}).status_code == 200
    assert client.post(url).json()["scene_set"] == {"changed": True, "as_run": 2, "now": 1}
    assert client.delete(sets).status_code == 204
    assert client.post(url).json()["scene_set"] == {"changed": True, "as_run": 2, "now": None}
    # The snapshot still starts without its set.
    orphan = client.post(url).json()
    assert _start(client, seeded, orphan["id"]).json()["scene_set_name"] == "Spots"


def test_a_scene_without_a_name_is_named_by_its_position_once(client, seeded) -> None:
    scene_set = _set(client, seeded, [SCENES[0], {"id": "S2", "prompt": "Put the CPU in the green box"}])
    assert [scene["name"] for scene in scene_set["scenes"]] == ["Near left", "Scene 2"]
    sets = f"/api/projects/{seeded.project_id}/scene-sets/{scene_set['id']}"
    reordered = client.put(sets, json={"name": "Spots", "scenes": scene_set["scenes"][::-1]}).json()
    assert [scene["name"] for scene in reordered["scenes"]] == ["Scene 2", "Near left"]  # stable once stored


def test_a_retake_is_a_new_photo_and_the_old_one_stays_while_a_run_shows_it(client, seeded) -> None:
    scene_set = _set(client, seeded)
    sets = f"/api/projects/{seeded.project_id}/scene-sets/{scene_set['id']}"
    photos = f"/api/projects/{seeded.project_id}/scene-photos"
    first = client.put(f"{sets}/scenes/S1/photo", files={"photo": ("a.png", _png(), "image/png")}).json()
    old = first["scenes"][0]["photo"]
    draft = _put(client, seeded, _body(seeded, scene_set)).json()
    evaluation = _start(client, seeded, draft["id"]).json()
    assert evaluation["scenes"][0]["photo"] == old

    retake = client.put(f"{sets}/scenes/S1/photo", files={"photo": ("b.png", _png((1, 2, 3)), "image/png")}).json()
    assert retake["scenes"][0]["photo"] != old
    assert client.get(f"{photos}/{old}").status_code == 200  # the evaluation still shows it
    assert client.delete(f"/api/projects/{seeded.project_id}/evaluations/{evaluation['id']}").status_code == 204
    client.put(f"{sets}/scenes/S1/photo", files={"photo": ("c.png", _png((4, 5, 6)), "image/png")})
    assert client.get(f"{photos}/{old}").status_code == 404


def test_same_keeps_one_model_order_in_every_scene() -> None:
    scenes = [Scene(id=f"S{n}", name="", prompt="p") for n in (1, 2)]
    a, b = uuid4(), uuid4()
    same = [(t.scene_id, t.model_id) for t in build_schedule(scenes, [a, b], 1, "same")]
    assert same == [("S1", a), ("S1", b), ("S2", a), ("S2", b)]
    blocked = [(t.scene_id, t.model_id) for t in build_schedule(scenes, [a, b], 1, "blocked")]
    assert blocked == [("S1", a), ("S1", b), ("S2", b), ("S2", a)]


async def test_replace_with_current_pose_takes_no_photo(client, db, seeded) -> None:
    class Runner:
        def capture_frame(self, *_args: object) -> None:
            pytest.fail("photo: false must not read a camera")

        def follower_of(self, *_args: object) -> None:
            raise EvaluationError("real arm", error_code="no_environment")

        def capture_start(self, *_args: object) -> SceneStart:
            return SceneStart(joints={"shoulder_pan": 2.0})

    capture = CapturePhoto(session_id="s", camera_key="overview", photo=False)
    image, start, others = await _capture(seeded.project_id, capture, Runner(), None)  # type: ignore[arg-type]
    assert image is None
    assert others == {}
    assert start.joints == {"shoulder_pan": 2.0}

    scene_set = _set(client, seeded)
    sets = f"/api/projects/{seeded.project_id}/scene-sets/{scene_set['id']}"
    photo = client.put(f"{sets}/scenes/S1/photo", files={"photo": ("a.png", _png(), "image/png")}).json()
    async with db() as session:
        updated = await EvaluationService(session).set_scene_start(
            seeded.project_id, UUID(scene_set["id"]), "S1", start
        )
    assert updated.scenes[0].photo == photo["scenes"][0]["photo"]  # the photo stays
    assert updated.scenes[0].start == start


async def test_a_photo_takes_every_camera_s_frame_with_it(seeded) -> None:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    class Runner:
        def capture_frame(self, _project: object, _session: object, key: str) -> np.ndarray:
            assert key == "overhead"
            return frame

        def capture_frames(self, *_args: object) -> dict[str, np.ndarray]:
            return {"overhead": frame, "useful_left": frame + 1, "useful_right": frame + 2}

        def follower_of(self, *_args: object) -> None:
            raise EvaluationError("real arm", error_code="no_environment")

        def capture_start(self, *_args: object) -> SceneStart:
            return SceneStart(joints={"shoulder_pan": 2.0})

    capture = CapturePhoto(session_id="s", camera_key="overhead")
    image, _start, others = await _capture(seeded.project_id, capture, Runner(), None)  # type: ignore[arg-type]
    assert image is not None
    assert sorted(others) == ["useful_left", "useful_right"]  # the photo's own camera is the photo
    assert all(jpeg.startswith(b"\xff\xd8") for jpeg in others.values())


async def test_a_started_draft_is_consumed_even_after_its_evaluation_is_deleted(client, db, seeded) -> None:
    """Review #15: Start after Delete → Keep never makes a second evaluation and recording."""
    draft = _put(client, seeded, _body(seeded, _set(client, seeded))).json()
    evaluation = _start(client, seeded, draft["id"]).json()
    url = f"/api/projects/{seeded.project_id}/evaluations/{evaluation['id']}"
    assert client.delete(url, params={"recordings": "keep"}).status_code == 204
    again = _start(client, seeded, draft["id"])
    assert (again.status_code, again.json()["error_code"]) == (409, "draft_consumed")
    assert again.json()["submitted_evaluation_id"] == evaluation["id"]
    assert await _count(db, EvaluationDB) == 0
    assert await _count(db, DatasetDB, DatasetDB.kind == "evaluation") == 1  # only the kept recording
    edited = _put(client, seeded, _body(seeded, _set(client, seeded)), UUID(draft["id"]))
    assert (edited.status_code, edited.json()["error_code"]) == (409, "draft_submitted")


def test_start_refuses_a_body_the_client_never_saw(client, db, seeded) -> None:
    """Review r2 #12: tab A acknowledged one robot; tab B saved another under the same draft id."""
    draft_id = uuid4()
    seen = _put(client, seeded, _body(seeded, _set(client, seeded)), draft_id).json()
    assert seen["body_hash"]
    changed = _put(client, seeded, _body(seeded, _set(client, seeded), trials_per_scene=3), draft_id).json()
    assert changed["body_hash"] != seen["body_hash"]
    refused = _start(client, seeded, str(draft_id), seen["body_hash"])
    assert (refused.status_code, refused.json()["error_code"]) == (409, "draft_changed")
    assert refused.json()["body_hash"] == changed["body_hash"]
    assert client.get(f"/api/projects/{seeded.project_id}/evaluations").json() == []
    started = _start(client, seeded, str(draft_id), changed["body_hash"])
    assert (started.status_code, started.json()["trials_per_scene"]) == (201, 3)
    assert client.post(f"/api/projects/{seeded.project_id}/evaluation-drafts/{draft_id}/start").status_code == 400


def test_an_already_started_draft_is_returned_only_for_the_body_that_started(client, db, seeded) -> None:
    """Review r3 #13: tab A acknowledged one body; tab B saved another and started it; A's Start must not be routed
    into B's run. The same hash again is the idempotent repeat."""
    draft_id = uuid4()
    seen_by_a = _put(client, seeded, _body(seeded, _set(client, seeded)), draft_id).json()["body_hash"]
    b_hash = _put(client, seeded, _body(seeded, _set(client, seeded), trials_per_scene=3), draft_id).json()["body_hash"]
    started = _start(client, seeded, str(draft_id), b_hash)
    assert started.status_code == 201
    refused = _start(client, seeded, str(draft_id), seen_by_a)
    assert (refused.status_code, refused.json()["error_code"]) == (409, "draft_changed")
    again = _start(client, seeded, str(draft_id), b_hash)
    assert (again.status_code, again.json()["id"]) == (200, started.json()["id"])


async def test_a_save_that_raced_a_start_changes_nothing(db, seeded, client, monkeypatch) -> None:
    """Review r4 #6: an autosave read the draft before Start consumed it and wrote after; the started body stays."""
    from services import evaluation_drafts

    started_body = EvaluationDraftBody.model_validate(_body(seeded, _set(client, seeded), trials_per_scene=3))
    late_body = EvaluationDraftBody.model_validate(_body(seeded, _set(client, seeded)))
    draft_id = uuid4()
    async with db() as session:
        await EvaluationDraftService(session).save(seeded.project_id, draft_id, started_body)
    started_hash = evaluation_drafts.body_hash(started_body.model_dump(mode="json"))
    stamp, raced = evaluation_drafts.now, [False]

    async def start_meanwhile() -> None:
        async with db() as other:
            await EvaluationDraftService(other).start(seeded.project_id, draft_id, started_hash)

    pending: list[asyncio.Task[None]] = []

    def now_after_start():  # the save has read the draft (not yet submitted); Start runs before it writes
        if not raced[0]:
            raced[0] = True
            pending.append(asyncio.get_running_loop().create_task(start_meanwhile()))
        return stamp()

    async with db() as session:
        service = EvaluationDraftService(session)
        row = await session.get(EvaluationDraftDB, str(draft_id))
        assert row is not None and row.submitted_evaluation_id is None
        monkeypatch.setattr(evaluation_drafts, "now", now_after_start)
        save = service.save(seeded.project_id, draft_id, late_body)
        orig_execute = session.execute

        async def execute_after_start(*args, **kwargs):
            if pending:
                await pending.pop()  # Start commits first
            return await orig_execute(*args, **kwargs)

        monkeypatch.setattr(session, "execute", execute_after_start)
        with pytest.raises(EvaluationError) as refused:
            await save
        assert refused.value.error_code == "draft_submitted"
    monkeypatch.setattr(evaluation_drafts, "now", stamp)
    async with db() as session:
        row = await session.get(EvaluationDraftDB, str(draft_id))
        assert row is not None and evaluation_drafts.body_hash(row.body) == started_hash
        stored = await session.scalar(select(EvaluationDB.draft_hash).where(EvaluationDB.draft_id == str(draft_id)))
        assert stored == started_hash
        late_hash = evaluation_drafts.body_hash(late_body.model_dump(mode="json"))
        with pytest.raises(EvaluationError) as changed:
            await EvaluationDraftService(session).start(seeded.project_id, draft_id, late_hash)
        assert changed.value.error_code == "draft_changed"


def test_per_model_execution_override_validates_rtc_per_model_and_roundtrips_on_clone(
    client, seeded, monkeypatch
) -> None:
    """Default execution can be RTC while one model overrides to Sync (non-RTC export allowed!), and vice versa."""
    from services import evaluation_drafts

    # First model supports RTC; second model does NOT support RTC.
    rtc_model_id, sync_model_id = seeded.model_ids
    monkeypatch.setattr(
        evaluation_drafts,
        "export_supports_rtc",
        lambda path: str(rtc_model_id) in str(path) or "model-0" in str(path),
    )

    set_id = _set(client, seeded)
    # Without override, default RTC rejects only the non-RTC model (models[1]).
    body = _body(
        seeded,
        set_id,
        models=[
            {"model_id": str(rtc_model_id), "backend": "torch", "variant": "original"},
            {"model_id": str(sync_model_id), "backend": "torch", "variant": "original"},
        ],
        control={"hz": 30, "execution": {"mode": "rtc", "execution_horizon": 20}, "grace_s": 3},
    )
    bad = _put(client, seeded, body).json()
    assert [(p["field"], p["code"]) for p in bad["problems"]] == [("models[1]", "model_not_rtc")]

    # Override models[1] to Sync -> draft has zero problems and starts cleanly!
    body["models"][1]["execution"] = {"mode": "sync", "request_threshold": 0.5}
    draft_id = uuid4()
    good = _put(client, seeded, body, draft_id).json()
    assert good["problems"] == []
    started = _start(client, seeded, str(draft_id), good["body_hash"])
    assert started.status_code == 201
    ev = started.json()
    assert ev["control"]["execution"]["mode"] == "rtc"
    assert ev["models"][0]["execution"] is None
    assert ev["models"][1]["execution"]["mode"] == "sync"

    # Run again (clone) preserves the per-model execution override!
    cloned = client.post(f"/api/projects/{seeded.project_id}/evaluations/{ev['id']}/run-again")
    assert cloned.status_code == 201
    c_body = cloned.json()["body"]
    assert c_body["control"]["execution"]["mode"] == "rtc"
    assert c_body["models"][0]["execution"] is None
    assert c_body["models"][1]["execution"]["mode"] == "sync"


def test_same_model_with_different_execution_and_colors(client, seeded, monkeypatch) -> None:
    """The same model can be added twice when execution mode differs, and each entry keeps its chosen color."""
    from services import evaluation_drafts

    monkeypatch.setattr(evaluation_drafts, "export_supports_rtc", lambda _path: True)
    model_id = seeded.model_ids[0]
    set_id = _set(client, seeded)

    # Same model twice with identical effective execution -> rejected as duplicate_model.
    dup = _put(
        client,
        seeded,
        _body(
            seeded,
            set_id,
            models=[
                {"model_id": str(model_id), "backend": "torch", "variant": "original", "color": "teal"},
                {"model_id": str(model_id), "backend": "torch", "variant": "original", "color": "orange"},
            ],
            control={"hz": 30, "execution": {"mode": "sync", "request_threshold": 0.25}, "grace_s": 3},
        ),
    ).json()
    assert [(p["field"], p["code"]) for p in dup["problems"]] == [("models[1]", "duplicate_model")]

    # Same model twice with Sync vs RTC -> allowed, each trial carries its model_slot (0 or 1) and colors roundtrip.
    draft_id = uuid4()
    body = _body(
        seeded,
        set_id,
        models=[
            {"model_id": str(model_id), "backend": "torch", "variant": "original", "color": "teal"},
            {
                "model_id": str(model_id),
                "backend": "torch",
                "variant": "original",
                "color": "orange",
                "execution": {"mode": "rtc", "execution_horizon": 25},
            },
        ],
        control={"hz": 30, "execution": {"mode": "sync", "request_threshold": 0.25}, "grace_s": 3},
    )
    good = _put(client, seeded, body, draft_id).json()
    assert good["problems"] == []
    started = _start(client, seeded, str(draft_id), good["body_hash"])
    assert started.status_code == 201
    ev = started.json()
    assert [m["color"] for m in ev["models"]] == ["teal", "orange"]
    assert ev["control"]["execution"]["request_threshold"] == 0.25
    slots = [t["model_slot"] for t in ev["trials"]]
    assert sorted(slots) == [0, 0, 1, 1]
    assert len(ev["model_scores"]) == 2
    assert [s["slot"] for s in ev["model_scores"]] == [0, 1]


def test_edit_existing_evaluation_in_place_preserves_scored_trials(client, db, seeded, monkeypatch) -> None:
    """PUT /evaluations/{id}/setup edits settings & schedule in place without wiping already-scored trials."""
    from services import evaluation_drafts

    monkeypatch.setattr(evaluation_drafts, "export_supports_rtc", lambda _path: True)
    m0, m1 = seeded.model_ids
    set_id = _set(client, seeded)

    draft_id = uuid4()
    body = _body(
        seeded,
        set_id,
        models=[{"model_id": str(m0), "backend": "torch", "variant": "original", "color": "blue"}],
        trials_per_scene=1,
        control={"hz": 30, "execution": {"mode": "sync", "request_threshold": 0.5}, "grace_s": 3},
    )
    saved = _put(client, seeded, body, draft_id).json()
    ev = _start(client, seeded, str(draft_id), saved["body_hash"]).json()
    ev_id = ev["id"]
    assert len(ev["trials"]) == 2  # 1 model x 2 scenes

    # Mark trial 0 as scored directly in DB to simulate a completed trial before editing.
    from sqlalchemy import update as sa_update

    from db.schema import EvaluationTrialDB

    async def _mark_scored() -> None:
        async with db() as session:
            await session.execute(
                sa_update(EvaluationTrialDB)
                .where(EvaluationTrialDB.evaluation_id == ev_id, EvaluationTrialDB.position == 0)
                .values(status="scored", result="success", attempt=1, episode_index=0, vibe_score=5, notes="great")
            )
            await session.commit()

    asyncio.run(_mark_scored())

    # Edit setup in place: change color, lower sync request_threshold, add m1, bump time_limit_s.
    edited_body = {
        **body,
        "models": [
            {"model_id": str(m0), "backend": "torch", "variant": "original", "color": "green"},
            {"model_id": str(m1), "backend": "torch", "variant": "original", "color": "purple"},
        ],
        "time_limit_s": 90,
        "control": {"hz": 30, "execution": {"mode": "sync", "request_threshold": 0.1}, "grace_s": 3},
    }
    resp = client.put(f"/api/projects/{seeded.project_id}/evaluations/{ev_id}/setup", json=edited_body)
    assert resp.status_code == 200, resp.text
    updated = resp.json()
    assert updated["id"] == ev_id
    assert [m["color"] for m in updated["models"]] == ["green", "purple"]
    assert updated["time_limit_s"] == 90
    assert updated["control"]["execution"]["request_threshold"] == 0.1
    assert len(updated["trials"]) == 4  # 2 models x 2 scenes
    scored = [t for t in updated["trials"] if t["status"] == "scored"]
    assert len(scored) == 1
    assert scored[0]["result"] == "success"
    assert scored[0]["vibe_score"] == 5
    assert scored[0]["notes"] == "great"
    assert scored[0]["episode_index"] == 0
    assert updated["status"] == "running"


