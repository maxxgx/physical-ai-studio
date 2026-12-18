"""Tests for multi-eval mode: setup, live tallying, partial-success scoring, timeout padding, results, Stream Deck."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_async_db_session, get_evaluation_runner, get_robot_simulation_service
from main import app
from runtime_session.registry import RuntimeSessionRegistry
from services.evaluation_runner import EvaluationRunner
from services.evaluation_service import EvaluationService
from streamdeck_companion.app import Controller
from streamdeck_companion.eval_mode import EvalClient, EvalSnapshot, eval_keys, eval_screen_lines

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .conftest import Seeded

SCENES: list[dict[str, Any]] = [
    {"id": "S1", "name": "Table 3 cups", "prompt": "Put all 3 cups into the bin"},
    {"id": "S2", "name": "Table 5 cups", "prompt": "Put all 5 cups into the bin"},
]


@pytest.fixture
def client(db, db_factory) -> Iterator[TestClient]:
    async def session():
        async with db() as opened:
            yield opened

    runner = EvaluationRunner(RuntimeSessionRegistry(), db=db_factory)
    app.dependency_overrides[get_async_db_session] = session
    app.dependency_overrides[get_evaluation_runner] = lambda: runner
    app.dependency_overrides[get_robot_simulation_service] = lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


def _create_scene_set(client: TestClient, seeded: Seeded) -> dict[str, Any]:
    res = client.post(f"/api/projects/{seeded.project_id}/scene-sets", json={"name": "Cups", "scenes": SCENES})
    assert res.status_code == 201, res.text
    return res.json()


def _start_multi_eval(
    client: TestClient,
    seeded: Seeded,
    scene_set: dict[str, Any],
    *,
    multi_eval: dict[str, Any] | None,
) -> dict[str, Any]:
    draft_id = str(uuid4())
    body = {
        "models": [{"model_id": str(seeded.model_ids[0]), "backend": "torch"}],
        "device": "auto",
        "scenes": {"source": "set", "scene_set_id": scene_set["id"]},
        "environment_id": str(seeded.environment_id),
        "trials_per_scene": 1,
        "order": "blocked",
        "time_limit_s": 120,
        "labels": [],
        "multi_eval": multi_eval,
    }
    saved = client.put(f"/api/projects/{seeded.project_id}/evaluation-drafts/{draft_id}", json=body)
    assert saved.status_code == 200, saved.text
    started = client.post(
        f"/api/projects/{seeded.project_id}/evaluation-drafts/{draft_id}/start",
        json={"body_hash": saved.json()["body_hash"]},
    )
    assert started.status_code == 201, started.text
    return started.json()


async def _mark_trial_running(db, project_id: UUID, evaluation_id: UUID, index: int) -> None:
    async with db() as session:
        service = EvaluationService(session)
        ev, trial = await service.trial(project_id, evaluation_id, index)
        await service.trial_started(project_id, ev, trial)


async def _mark_trial_stopped(db, project_id: UUID, evaluation_id: UUID, index: int) -> None:
    async with db() as session:
        service = EvaluationService(session)
        _ev, trial = await service.trial(project_id, evaluation_id, index)
        await service.trial_stopped(project_id, evaluation_id, trial, ended_by="operator", episode_index=0, error=None)


@pytest.mark.asyncio
async def test_multi_eval_fixed_and_per_scene_counts_partial_success_and_results(
    client: TestClient, seeded: Seeded, db
) -> None:
    """Fixed count N + per-scene override: live tallying, early finish pads fails, full pass vs partial results."""
    scene_set = _create_scene_set(client, seeded)
    ev = _start_multi_eval(
        client,
        seeded,
        scene_set,
        multi_eval={"target_count": 3, "scene_counts": {"S2": 5}},
    )
    assert ev["multi_eval"] == {"target_count": 3, "scene_counts": {"S2": 5}}
    eid = ev["id"]
    base = f"/api/projects/{seeded.project_id}/evaluations/{eid}"

    # Trial 0 (S1, target=3): tally 1 ok, 1 fail live while running, then finish early -> pads 3rd as fail (1/3 -> fail)
    await _mark_trial_running(db, seeded.project_id, UUID(eid), 0)
    patch1 = client.patch(f"{base}/trials/0", json={"attempt": 1, "item_outcomes": ["success"]})
    assert patch1.status_code == 200, patch1.text
    assert patch1.json()["item_outcomes"] == ["success"]

    patch2 = client.patch(f"{base}/trials/0", json={"attempt": 1, "item_outcomes": ["success", "fail"]})
    assert patch2.status_code == 200, patch2.text
    assert patch2.json()["item_outcomes"] == ["success", "fail"]

    # Stop & finalize without sending item_outcomes -> keeps tallied items & pads missing 3rd item as fail
    await _mark_trial_stopped(db, seeded.project_id, UUID(eid), 0)
    score0 = client.post(f"{base}/trials/0/result", json={"result": None, "attempt": 1})
    assert score0.status_code == 200, score0.text
    t0 = score0.json()
    assert t0["status"] == "scored"
    assert t0["result"] == "fail"
    assert t0["item_outcomes"] == ["success", "fail", "fail"]

    # Trial 1 (S2, scene override target=5): all 5 succeed -> result derived as "success"
    await _mark_trial_running(db, seeded.project_id, UUID(eid), 1)
    await _mark_trial_stopped(db, seeded.project_id, UUID(eid), 1)
    score1 = client.post(
        f"{base}/trials/1/result",
        json={"result": None, "attempt": 1, "item_outcomes": ["success"] * 5},
    )
    assert score1.status_code == 200, score1.text
    t1 = score1.json()
    assert t1["result"] == "success"
    assert t1["item_outcomes"] == ["success"] * 5

    # Evaluation summary & model_scores reflect both full trials (1/2) and items (6/8)
    fetched = client.get(base).json()
    assert fetched["status"] == "finished"
    ms = fetched["model_scores"][0]
    assert ms["successes"] == 1
    assert ms["n"] == 2
    assert ms["items_succeeded"] == 6
    assert ms["items_total"] == 8

    # Results endpoint aggregates item_success_rate + Wilson CI + avg_items_succeeded per cell and model
    res = client.get(f"{base}/results")
    assert res.status_code == 200, res.text
    data = res.json()
    m_res = data["models"][0]
    assert m_res["successes"] == 1
    assert m_res["n"] == 2
    assert m_res["items_succeeded"] == 6
    assert m_res["items_total"] == 8
    assert m_res["item_success_rate"] == pytest.approx(0.75)
    assert 0.0 < m_res["item_ci_low"] < 0.75 < m_res["item_ci_high"] < 1.0
    assert m_res["avg_items_succeeded"] == pytest.approx(3.0)

    c0, c1 = data["cells"]
    assert (c0["items_succeeded"], c0["items_total"]) == (1, 3)
    assert (c1["items_succeeded"], c1["items_total"]) == (5, 5)


@pytest.mark.asyncio
async def test_multi_eval_timeout_preserves_partial_success_and_pads_remaining(
    client: TestClient, seeded: Seeded, db
) -> None:
    """Timeout keeps partial successes already tallied and pads remaining target items as fail."""
    scene_set = _create_scene_set(client, seeded)
    ev = _start_multi_eval(client, seeded, scene_set, multi_eval={"target_count": 4, "scene_counts": {}})
    eid = UUID(ev["id"])
    base = f"/api/projects/{seeded.project_id}/evaluations/{eid}"

    await _mark_trial_running(db, seeded.project_id, eid, 0)
    resp = client.patch(f"{base}/trials/0", json={"attempt": 1, "item_outcomes": ["success", "success"]})
    assert resp.status_code == 200

    async with db() as session:
        service = EvaluationService(session)
        fresh_ev, fresh_trial = await service.trial(seeded.project_id, eid, 0)
        timed_out = await service.trial_timed_out(seeded.project_id, fresh_ev, fresh_trial, episode_index=0)
    assert timed_out.status == "scored"
    assert timed_out.result == "fail"
    assert timed_out.item_outcomes == ["success", "success", "fail", "fail"]


@pytest.mark.asyncio
async def test_multi_eval_open_ended_no_padding_and_run_again_preserves_config(
    client: TestClient, seeded: Seeded, db
) -> None:
    """Open-ended multi-eval (target_count=None) does not pad items; clone/edit preserves multi_eval."""
    scene_set = _create_scene_set(client, seeded)
    ev = _start_multi_eval(client, seeded, scene_set, multi_eval={"target_count": None, "scene_counts": {}})
    eid = UUID(ev["id"])
    base = f"/api/projects/{seeded.project_id}/evaluations/{eid}"

    await _mark_trial_running(db, seeded.project_id, eid, 0)
    await _mark_trial_stopped(db, seeded.project_id, eid, 0)
    scored = client.post(
        f"{base}/trials/0/result",
        json={"result": None, "attempt": 1, "item_outcomes": ["success", "success", "fail", "success"]},
    )
    assert scored.status_code == 200, scored.text
    assert scored.json()["item_outcomes"] == ["success", "success", "fail", "success"]
    assert scored.json()["result"] == "fail"

    # Run again clones multi_eval into the new draft
    cloned = client.post(f"{base}/run-again")
    assert cloned.status_code == 201, cloned.text
    assert cloned.json()["body"]["multi_eval"] == {"target_count": None, "scene_counts": {}}

    # Standard eval rejects item_outcomes
    std = _start_multi_eval(client, seeded, scene_set, multi_eval=None)
    await _mark_trial_running(db, seeded.project_id, UUID(std["id"]), 0)
    bad = client.patch(
        f"/api/projects/{seeded.project_id}/evaluations/{std['id']}/trials/0",
        json={"attempt": 1, "item_outcomes": ["success"]},
    )
    assert bad.status_code == 400
    assert bad.json()["error_code"] == "not_multi_eval"


@pytest.mark.asyncio
async def test_streamdeck_multi_eval_keys_tally_and_auto_finish() -> None:
    """Stream Deck EVAL mode renders FINISH / +1 OK / +1 FAIL for multi-eval and auto-finishes at target N."""
    ev_data = {
        "id": "e1",
        "multi_eval": {"target_count": 3, "scene_counts": {}},
        "models": [{"model_id": "m1", "name": "pi05"}],
        "scenes": [{"id": "S1", "name": "Cups"}],
        "labels": [{"id": "l1", "name": "Slip", "color": "orange", "builtin": None}],
        "live": {"index": 0, "attempt": 1, "phase": "running", "session_id": "s1"},
        "trials": [
            {
                "index": 0,
                "attempt": 1,
                "model_id": "m1",
                "scene_id": "S1",
                "status": "running",
                "editable": False,
                "label_ids": [],
                "item_outcomes": ["success"],
            }
        ],
    }
    snap = EvalSnapshot(project_id="p1", evaluation_id="e1", evaluation=ev_data)
    keys = eval_keys(snap, {"session_id": "s1"})
    assert [k.label for k in keys[:4]] == ["FINISH", "+1 OK", "+1 FAIL", "HOLD"]
    assert keys[0].detail == "1/3"
    assert eval_screen_lines(snap, {"session_id": "s1"})[0] == "EVAL · T01/1 · 1/3"

    calls: list[tuple[str, str, dict[str, Any]]] = []

    class FakeClient(EvalClient):
        def __init__(self) -> None:
            super().__init__("http://fake")

        async def patch(self, path: str, body: dict[str, Any], *, timeout_s: float = 15.0) -> tuple[bool, Any]:
            calls.append(("PATCH", path, body))
            return True, {"item_outcomes": body["item_outcomes"]}

        async def post(self, path: str, body: dict[str, Any], *, timeout_s: float = 60.0) -> tuple[bool, Any]:
            calls.append(("POST", path, body))
            return True, {"status": "scored", "item_outcomes": body.get("item_outcomes")}

        async def refresh(self, project_id: str, evaluation_id: str) -> dict[str, Any] | None:
            return ev_data

    ctrl = Controller(eval_client=FakeClient())
    ctrl.state = {"session_id": "s1"}
    ctrl.eval_snapshot = snap
    ctrl.mode = "eval"

    # Item 2/3 -> PATCH live tally
    ack1 = await ctrl._exec_eval_step({"command": "eval:tally_item", "outcome": "fail"})
    assert ack1.ok
    assert calls[-1][0] == "PATCH"
    assert calls[-1][2]["item_outcomes"] == ["success", "fail"]

    # Item 3/3 -> hits target_count=3 -> auto-finishes via POST /result
    ack2 = await ctrl._exec_eval_step({"command": "eval:tally_item", "outcome": "success"})
    assert ack2.ok
    assert calls[-1][0] == "POST"
    assert calls[-1][1].endswith("/trials/0/result")
    assert calls[-1][2]["item_outcomes"] == ["success", "fail", "success"]
