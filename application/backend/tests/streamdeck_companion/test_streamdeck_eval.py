"""Tests for Stream Deck Neo & Stream Deck + EVAL mode (keys, one-tap labels, Vibe dial, touch strip)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from streamdeck_companion import eval_mode
from streamdeck_companion.app import Controller
from streamdeck_companion.eval_mode import EvalClient, EvalSnapshot
from streamdeck_companion.render import key_image, touchscreen_image

if TYPE_CHECKING:
    from PIL import Image


class FakeDeck:
    def __init__(self, *, dials: bool = True, rows: int = 2, cols: int = 4, grid: bool = False) -> None:
        self._dials = dials
        self._rows = rows
        self._cols = cols
        self._grid = grid
        self.keys: dict[int, Image.Image] = {}
        self.screens: list[Image.Image] = []
        self.touchscreens: list[Image.Image] = []

    @property
    def has_dials(self) -> bool:
        return self._dials

    @property
    def key_rows(self) -> int:
        return self._rows

    @property
    def key_cols(self) -> int:
        return self._cols

    @property
    def is_grid_deck(self) -> bool:
        return self._grid

    def set_key(self, index: int, image: Image.Image) -> None:
        self.keys[index] = image

    def set_screen(self, image: Image.Image) -> None:
        self.screens.append(image)

    def set_touchscreen(self, image: Image.Image) -> None:
        self.touchscreens.append(image)

    def set_touch_colour(self, index: int, colour: str) -> None:
        pass


class FakeEvalClient(EvalClient):
    def __init__(self) -> None:
        super().__init__("http://127.0.0.1:3001")
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def post(self, path: str, body: dict[str, Any], *, timeout_s: float = 60.0) -> tuple[bool, Any]:
        self.calls.append(("POST", path, body))
        if path.endswith("/prepare"):
            return True, {"prepare_token": "tok-1"}
        return True, {"ok": True}

    async def patch(self, path: str, body: dict[str, Any], *, timeout_s: float = 15.0) -> tuple[bool, Any]:
        self.calls.append(("PATCH", path, body))
        return True, {"vibe_score": body.get("vibe_score"), "label_ids": body.get("add_label_ids") or []}

    async def refresh(self, project_id: str, evaluation_id: str) -> dict[str, Any] | None:
        return None


def _sample_eval(*, running: bool = False) -> dict[str, Any]:
    return {
        "id": "eval-1",
        "project_id": "proj-1",
        "models": [{"model_id": "m1", "name": "Alfie 30k"}],
        "scenes": [{"id": "s1", "name": "Left vial", "start": {"joints": {"left_elbow": 90.0}}}],
        "labels": [
            {"id": "l1", "name": "Grasp slip", "color": "orange", "key": "1", "builtin": None},
            {"id": "l2", "name": "Recovered", "color": "green", "key": "2", "builtin": None},
            {"id": "l3", "name": "Slow", "color": "blue", "key": "3", "builtin": None},
            {"id": "lt", "name": "Timeout", "color": "gray", "key": None, "builtin": "timeout"},
        ],
        "live": {"index": 0, "attempt": 1, "session_id": "sess-1", "phase": "running"} if running else None,
        "current_trial": 0 if running else None,
        "next_trial": None if running else 0,
        "trials": [
            {
                "index": 0,
                "model_id": "m1",
                "scene_id": "s1",
                "status": "running" if running else "pending",
                "attempt": 1 if running else 0,
                "label_ids": [],
                "vibe_score": None,
                "editable": False,
            }
        ],
    }


def test_eval_keys_between_and_running_with_one_tap_labels() -> None:
    state = {"session_id": "sess-1", "project_id": "proj-1"}
    snap = EvalSnapshot("proj-1", "eval-1", _sample_eval(running=False))
    keys = eval_mode.eval_keys(snap, state)
    assert len(keys) == 8
    assert keys[0].label == "START" and not keys[0].enabled
    assert keys[1].label == "SCENE RDY" and keys[1].enabled
    # Between trials: key 2 is GO START
    assert keys[2].label == "GO START" and keys[2].enabled
    assert [keys[4].label, keys[5].label, keys[6].label] == ["Grasp slip", "Recovered", "Slow"]

    # Scene ready unlocks MOVE+GO
    snap.scene_ready = True
    snap.scene_ready_key = snap.trial_key()
    keys_ready = eval_mode.eval_keys(snap, state)
    assert keys_ready[0].label == "MOVE+GO" and keys_ready[0].enabled

    # Running puts one-tap colored labels on bottom keys 4, 5, 6 and ABORT on key 7
    snap_run = EvalSnapshot("proj-1", "eval-1", _sample_eval(running=True))
    run_keys = eval_mode.eval_keys(snap_run, state)
    assert [k.label for k in run_keys] == ["T01", "SUCCESS", "FAIL", "HOLD", "Grasp slip", "Recovered", "Slow", "ABORT"]
    assert run_keys[4].colour == "#e68619"
    assert run_keys[5].colour == "#26ab66"
    assert run_keys[6].colour == "#378ef0"

    # Rendering works for keys and Stream Deck + 800x100 touch strip
    for k in run_keys:
        img = key_image(k)
        assert img.size == (96, 96)
    strip = touchscreen_image([("Vibe", "DIAL 1", "4/5 · Good", 0.8, "#378ef0")] * 4)
    assert strip.size == (800, 100)


@pytest.mark.asyncio
async def test_streamdeck_plus_vibe_dial_and_one_tap_label_and_start() -> None:
    client = FakeEvalClient()
    ctrl = Controller(eval_client=client)
    deck = FakeDeck(dials=True)
    ctrl.attach_deck(deck)
    ctrl.state = {"session_id": "sess-1", "project_id": "proj-1"}

    # Auto-switches to EVAL mode when evaluation snapshot arrives
    ctrl.set_eval_snapshot(("proj-1", "eval-1", _sample_eval(running=False)))
    assert ctrl.mode == "eval"
    assert len(deck.touchscreens) >= 1

    # Press GO START (key 2) -> reset-scene without starting trial
    await ctrl.press(2)
    assert client.calls[-1] == (
        "POST",
        "/api/projects/proj-1/evaluations/eval-1/trials/0/reset-scene",
        {"session_id": "sess-1", "arm": True, "objects": False},
    )
    client.calls.clear()

    # Press SCENE RDY (key 1), then MOVE+GO (key 0) -> prepare -> reset-scene -> start
    await ctrl.press(1)
    assert ctrl.eval_snapshot is not None and ctrl.eval_snapshot.is_scene_ready()
    await ctrl.press(0)
    paths = [p for _, p, _ in client.calls]
    assert paths == [
        "/api/projects/proj-1/evaluations/eval-1/trials/0/prepare",
        "/api/projects/proj-1/evaluations/eval-1/trials/0/reset-scene",
        "/api/projects/proj-1/evaluations/eval-1/trials/0/start",
    ]

    # Switch snapshot to running: turn Dial 1 -> Vibe score 1..5, tap key 5 -> toggle "Recovered"
    client.calls.clear()
    ctrl.set_eval_snapshot(("proj-1", "eval-1", _sample_eval(running=True)))
    await ctrl.dial_turn(0, 1)
    await ctrl.dial_turn(0, 1)
    assert ctrl.eval_snapshot.vibe_score() == 2
    assert client.calls[-1] == (
        "PATCH",
        "/api/projects/proj-1/evaluations/eval-1/trials/0",
        {"attempt": 1, "vibe_score": 2},
    )

    await ctrl.press(5)  # one-tap Recovered label
    assert client.calls[-1] == (
        "PATCH",
        "/api/projects/proj-1/evaluations/eval-1/trials/0",
        {"attempt": 1, "add_label_ids": ["l2"], "remove_label_ids": []},
    )

    # Press SUCCESS (key 1) -> scores trial including vibe_score
    await ctrl.press(1)
    assert client.calls[-1] == (
        "POST",
        "/api/projects/proj-1/evaluations/eval-1/trials/0/result",
        {"result": "success", "attempt": 1, "vibe_score": 2},
    )


@pytest.mark.asyncio
async def test_streamdeck_mk2_grid_layout_mapping_and_vibe_keys() -> None:
    """Stream Deck MK.2 (5x3 grid) places the 8 view keys in cols 0..3 of rows 0..1,
    VIBE + / VIBE - in col 4 (indices 4 & 9), and slices the info strip across row 2 (indices 10..14)."""
    client = FakeEvalClient()
    ctrl = Controller(eval_client=client)
    mk2 = FakeDeck(dials=False, rows=3, cols=5, grid=True)
    ctrl.attach_deck(mk2)
    ctrl.state = {"session_id": "sess-1", "project_id": "proj-1"}
    ctrl.set_eval_snapshot(("proj-1", "eval-1", _sample_eval(running=True)))

    # Physical keys 0..3 (row 0) and 5..8 (row 1) hold the 8 view keys; 4 and 9 hold VIBE+ / VIBE-.
    assert set(mk2.keys.keys()) == {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
    assert len(mk2.screens) >= 1

    # Physical key 6 -> view key 5 ("Recovered" label)
    await ctrl.press(6)
    assert client.calls[-1] == (
        "PATCH",
        "/api/projects/proj-1/evaluations/eval-1/trials/0",
        {"attempt": 1, "add_label_ids": ["l2"], "remove_label_ids": []},
    )

    # Physical key 4 (row 0, col 4) -> VIBE +
    await ctrl.press(4)
    assert ctrl.eval_snapshot is not None and ctrl.eval_snapshot.vibe_score() == 1
    await ctrl.press(4)
    assert ctrl.eval_snapshot.vibe_score() == 2
    # Physical key 9 (row 1, col 4) -> VIBE -
    await ctrl.press(9)
    assert ctrl.eval_snapshot.vibe_score() == 1

    # Physical key 10 (row 2, col 0) cycles mode backwards; key 14 (row 2, col 4) cycles forward
    await ctrl.press(14)
    assert ctrl.mode != "eval"
    await ctrl.press(10)
    assert ctrl.mode == "eval"
