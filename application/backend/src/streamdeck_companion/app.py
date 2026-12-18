"""The Stream Deck companion: a second client of the browser's runtime session, on its bus.

It finds the session the Studio page opened (``/api/runtime/sessions/ws``), joins that session's bus
the way the session's own workers do, reads its state (``get_state``, then every ``evt/session``
message and part status) and sends the same commands the page sends. The page keeps working
alongside it: both see every change, whoever made it. When the session or the deck goes away it
waits for the next one.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from loguru import logger

from streamdeck_companion import eval_mode, logic
from streamdeck_companion.eval_mode import EVAL_ACTION_PREFIX, VIBE_NAMES, EvalClient, EvalSnapshot
from streamdeck_companion.logic import HOLD_KEY, MODE_KEYS, MODES, TOUCH_NEXT, TOUCH_PREVIOUS, Key, Mode
from streamdeck_companion.render import key_image, screen_image, touchscreen_image

if TYPE_CHECKING:
    from PIL import Image

_MESSAGE_S = 4.0
"""How long a refusal stays on the screen, like the page's toast."""
_HOLD_FRAME_S = 0.05
"""How often a held key's fill is redrawn."""
_REQUEST_TIMEOUT_S = 600.0
"""As the page's socket: every handler bounds its own work (saving an episode encodes its videos)."""
MEMORY = Path.home() / ".cache" / "physicalai-studio" / "streamdeck.json"
"""The last model control seen per model, so the deck can run a model again after its own restart."""


@dataclass(frozen=True)
class Ack:
    ok: bool
    message: str = ""


class Deck(Protocol):
    """What the companion draws on; the real one wraps a ``StreamDeck`` device."""

    def set_key(self, index: int, image: Image.Image) -> None: ...
    def set_screen(self, image: Image.Image) -> None: ...
    def set_touchscreen(self, image: Image.Image) -> None: ...
    def set_touch_colour(self, index: int, colour: str) -> None: ...
    @property
    def has_dials(self) -> bool: ...
    @property
    def key_rows(self) -> int: ...
    @property
    def key_cols(self) -> int: ...
    @property
    def is_grid_deck(self) -> bool: ...

    """True for 5x3+ key-grid decks without a strip/dials (MK.2, Original 15-key, XL)."""


Requester = Callable[[dict[str, Any]], Awaitable[Ack]]
TaskLookup = Callable[[str, str], Awaitable[str]]
"""``(kind, id) -> default task``: kind is ``model`` (its dataset's task) or ``dataset``."""


class ModelControls:
    """The last model control seen for each model, kept on disk."""

    def __init__(self, path: Path | None = MEMORY) -> None:
        self.path = path
        self._controls: dict[str, dict[str, Any]] = {}
        if path is not None:
            with contextlib.suppress(OSError, ValueError):
                self._controls = json.loads(path.read_text())

    def get(self, model_id: str | None) -> dict[str, Any] | None:
        return self._controls.get(model_id) if model_id else None

    def home(self) -> dict[str, float] | None:
        """A home pose written into the file by hand (``"home": {"left_elbow": 110, ...}``), if any."""
        home = self._controls.get("home")
        if isinstance(home, dict) and home and all(isinstance(value, int | float) for value in home.values()):
            return {str(name): float(value) for name, value in home.items()}
        return None

    def remember(self, model_id: str, control: dict[str, Any]) -> None:
        if self._controls.get(model_id) == control:
            return
        self._controls[model_id] = control
        if self.path is not None:
            with contextlib.suppress(OSError):
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self._controls, indent=1))


class Controller:
    """Turns key presses into commands and the session's state into key images."""

    def __init__(
        self,
        controls: ModelControls | None = None,
        task_lookup: TaskLookup | None = None,
        eval_client: EvalClient | None = None,
    ) -> None:
        self.mode: Mode = "dagger"
        self.state: dict[str, Any] | None = None
        self.statuses: dict[str, dict[str, Any]] = {}
        self.context = logic.Context()
        self.controls = controls or ModelControls(None)
        self.task_lookup = task_lookup
        self.eval_client = eval_client
        self.project_id: str | None = None
        self.eval_snapshot: EvalSnapshot | None = None
        self._move_cancelled = False
        self.requester: Requester | None = None
        self.deck: Deck | None = None
        self._message: tuple[str, float] | None = None
        self._drawn: dict[int, tuple[Key, float | None, bool]] = {}
        """What each key shows now: the key, its long-press fill and its working mark."""
        self._screen: tuple[Any, ...] | None = None
        self._touchscreen: tuple[Any, ...] | None = None
        self._tasks_for: tuple[str | None, str | None] = (None, None)
        self._lock = asyncio.Lock()
        self._working: int | None = None
        """The key whose commands are being sent, drawn with a working mark."""
        self._cancel = False
        """HOLD was pressed while a key's commands were being sent: send none of the rest."""
        self._holding: tuple[int, Key, float] | None = None
        """A key being held to confirm: its index, the key as pressed, and when the press began."""
        self._hold_task: asyncio.Task[None] | None = None
        self._recording_since: float | None = None
        """When the open episode started, as this companion saw it; ``None``: none open, or started unseen."""
        self._recording_seen = False
        self._pressed: set[int] = set()
        """Keys down now."""
        self._presses = 0
        """Counts presses: a held key acts only if no other key was pressed since it went down."""
        self._hold_press = 0
        self._running: tuple[int, asyncio.Task[None], Requester | None] | None = None
        """A hold-to-run key (HOME) keeping its move going while it stays down."""
        if (home := self.controls.home()) is not None:
            self.context.home = home
        self._generation = 0
        """Counts episodes opening and closing and sessions coming and going: a held key acts only within one."""

    # -- what the session says --------------------------------------------------------------------

    async def on_state(self, state: dict[str, Any] | None) -> None:
        recording = logic.is_recording(state)
        if recording != logic.is_recording(self.state) or (state or {}).get("session_id") != (self.state or {}).get(
            "session_id"
        ):
            self._generation += 1
        if not recording:
            self._recording_since, self._recording_seen = None, False
        elif not self._recording_seen:
            # Started while we watched: time it. Already open when we joined: its length is unknown.
            self._recording_since = time.monotonic() if self.state is not None else None
            self._recording_seen = True
        self.state = state
        model_id = ((state or {}).get("model") or {}).get("model_id")
        if (control := logic.model_control_of(state)) is not None and model_id:
            self.controls.remember(str(model_id), control)
        self.context.model_control = logic.model_control_of(state) or self.controls.get(model_id)
        await self._refresh_tasks()
        self.draw()

    def on_status(self, status: dict[str, Any]) -> None:
        component = status.get("component")
        if component:
            self.statuses[component] = status
        self.draw()

    def on_error(self, message: str) -> None:
        self.show(message)

    async def _refresh_tasks(self) -> None:
        state = self.state or {}
        model = state.get("model") or {}
        dataset = state.get("dataset") or {}
        wanted = (model.get("model_id"), dataset.get("dataset_id"))
        if wanted == self._tasks_for or self.task_lookup is None:
            return
        self._tasks_for = wanted
        model_task = await self.task_lookup("model", str(wanted[0])) if wanted[0] else ""
        tasks = model.get("tasks") or []
        if tasks and model_task not in tasks:
            model_task = tasks[0]  # the page picks the first of a model's fixed tasks too
        self.context.model_task = model_task
        self.context.dataset_task = await self.task_lookup("dataset", str(wanted[1])) if wanted[1] else ""

    # -- the deck ------------------------------------------------------------------------------------

    async def on_session_summary(self, summary: dict[str, Any] | None) -> None:
        """Seed minimal session metadata from ``/api/runtime/sessions/ws`` before the first bus ``state`` arrives.

        Allows EVAL mode to find and drive the active evaluation immediately even if the Studio server
        does not implement ``get_state`` on the Zenoh bus.
        """
        if summary is None:
            self.project_id = None
            return
        pid = summary.get("project_id")
        if pid:
            self.project_id = str(pid)
        if self.state is None:
            self.state = {
                "session_id": summary.get("session_id"),
                "project_id": self.project_id,
                "environment": ({"name": summary.get("environment_name")} if summary.get("environment_name") else None),
            }
            self.draw()

    def set_eval_snapshot(self, found: tuple[str, str, dict[str, Any]] | None) -> None:
        if found is None:
            if self.eval_snapshot is not None:
                logger.info("EVAL mode detached from evaluation {}", self.eval_snapshot.evaluation_id)
                self.eval_snapshot = None
                self.draw()
            return
        project_id, evaluation_id, data = found
        prev = self.eval_snapshot
        if prev is not None and prev.evaluation_id == evaluation_id:
            old_phase = prev.phase()
            prev.evaluation = data
            if prev.trial_key() != prev.scene_ready_key:
                prev.scene_ready = False
                prev.scene_ready_key = ""
            if prev.phase() != old_phase:
                logger.info("EVAL {} phase {} -> {}", evaluation_id, old_phase, prev.phase())
        else:
            self.eval_snapshot = EvalSnapshot(project_id=project_id, evaluation_id=evaluation_id, evaluation=data)
            if self.mode != "arms":
                self.mode = "eval"
            logger.info(
                "EVAL mode attached to evaluation {} (phase={}, labels={})",
                evaluation_id,
                self.eval_snapshot.phase(),
                [lbl.get("name") for lbl in self.eval_snapshot.tappable_labels()],
            )
        self.draw()

    def keys(self) -> list[Key]:
        since = self._recording_since
        self.context.recording_s = None if since is None else time.monotonic() - since
        if self.mode == "eval":
            return eval_mode.eval_keys(self.eval_snapshot, self.state)
        return logic.all_keys(self.mode, self.state, self.statuses, self.context)

    def _screen_lines(self) -> tuple[str, str]:
        if self.mode == "eval":
            return eval_mode.eval_screen_lines(self.eval_snapshot, self.state)
        return logic.screen_lines(self.mode, self.state, self.context)

    def _plus_cells(self) -> list[tuple[str, str, str, float, str]]:
        """Four 200x100 touch-strip cells for Stream Deck + (Dial 1..4)."""
        lines = self._screen_lines()
        driver_colour = logic.driver(self.state)[1]
        if self.mode == "eval" and self.eval_snapshot is not None:
            snap = self.eval_snapshot
            trial = snap.current_trial()
            total = len(snap.evaluation.get("trials") or [])
            idx = (int(trial.get("index", 0)) + 1) if trial is not None else total
            vibe = snap.vibe_score()
            if vibe is not None:
                v_name, v_hex = VIBE_NAMES[vibe]
                c0 = ("Vibe", "DIAL 1", f"{vibe}/5 · {v_name}", vibe / 5.0, v_hex)
            else:
                c0 = ("Vibe", "DIAL 1", "Unrated", 0.0, logic.DISABLED)

            labels = snap.tappable_labels()
            carried = set((trial or {}).get("label_ids") or [])
            pages = max(1, (len(labels) + 1) // 2) if len(labels) > 3 else 1
            page = (snap.label_page % pages) + 1
            c1 = (
                "Labels",
                f"{len(carried)} ON" if carried else f"P{page}/{pages}",
                f"{len(labels)} tags" if labels else "None",
                min(1.0, len(carried) / max(1, len(labels))) if labels else 0.0,
                logic.SAVE if carried else logic.HOLDING,
            )

            scene_num, _ = snap.trial_scene(trial)
            ready = snap.is_scene_ready()
            phase = snap.phase()
            if phase == "running":
                c2 = ("Trial", f"S{scene_num}", f"T{idx:02d}/{total} REC", 1.0, logic.POLICY)
            elif phase == "moving":
                c2 = ("Arm", f"S{scene_num}", "Moving…", 0.6, logic.HOLDING)
            else:
                c2 = (
                    "Scene",
                    f"S{scene_num}" if scene_num else "",
                    "Ready" if ready else "Not ready",
                    1.0 if ready else 0.0,
                    logic.SAVE if ready else logic.DISCARD,
                )

            c3 = ("Mode", f"T{idx:02d}/{total}", "EVAL", 1.0, driver_colour)
            return [c0, c1, c2, c3]

        return [
            ("Mode", "DIAL 1", logic.MODE_LABELS[self.mode], 1.0, driver_colour),
            ("Driver", "", logic.driver(self.state)[0], 1.0 if self.state else 0.0, driver_colour),
            ("Status", "", lines[1][:16], 1.0 if logic.is_recording(self.state) else 0.2, driver_colour),
            ("Turn", "DIAL 4", "Switch mode", 0.5, logic.HOLDING),
        ]

    def show(self, message: str) -> None:
        self._message = (message, time.monotonic() + _MESSAGE_S)
        self.draw()

    def _grid_extra_keys(self) -> dict[int, Key]:
        """Extra keys for 5x3+ grid decks (MK.2 / Original 15-key / XL) beyond the 8 logical view keys.

        MK.2 layout (5 columns x 3 rows, indices 0..14):
          Row 0: [view 0] [view 1] [view 2] [view 3] [Prev mode / Vibe -]
          Row 1: [view 4] [view 5] [view 6] [view 7] [Next mode / Vibe +]
          Row 2: [  --- info bar across cols 0..4 (indices 10..14) ---  ]
        """
        if self.deck is None or not self.deck.is_grid_deck:
            return {}
        cols = self.deck.key_cols
        top_right = 4  # row 0, col 4
        mid_right = cols + 4  # row 1, col 4
        if self.mode == "eval" and self.eval_snapshot is not None:
            vibe = self.eval_snapshot.vibe_score()
            vibe_detail = f"{vibe}/5" if vibe else "unrated"
            vibe_colour = VIBE_NAMES[vibe][1] if vibe else logic.HOLDING
            can_vibe = self.eval_snapshot.editable_trial() is not None
            return {
                top_right: Key(
                    "VIBE +",
                    vibe_colour if can_vibe else logic.DISABLED,
                    ({"command": "eval:vibe_delta", "delta": 1},) if can_vibe else None,
                    detail=vibe_detail,
                    reason="Run a trial to rate Vibe",
                ),
                mid_right: Key(
                    "VIBE -",
                    vibe_colour if can_vibe else logic.DISABLED,
                    ({"command": "eval:vibe_delta", "delta": -1},) if can_vibe else None,
                    detail="mode: row3" if can_vibe else vibe_detail,
                    reason="Run a trial to rate Vibe",
                ),
            }
        return {
            top_right: Key("PREV", logic.HOLDING, ({"command": "deck:prev_mode"},), detail="Mode"),
            mid_right: Key("NEXT", logic.HOLDING, ({"command": "deck:next_mode"},), detail="Mode"),
        }

    def _view_to_device_key(self, view_index: int) -> int:
        """Map a logical 0..7 view index to its physical device key index."""
        if self.deck is not None and self.deck.is_grid_deck:
            cols = self.deck.key_cols
            return view_index if view_index < 4 else cols + (view_index - 4)
        return view_index

    def _device_to_view_key(self, device_index: int) -> int | None:
        """Map a physical device key index back to a logical 0..7 view index, or None for grid extra/info keys."""
        if self.deck is not None and self.deck.is_grid_deck:
            cols = self.deck.key_cols
            if 0 <= device_index < 4:
                return device_index
            if cols <= device_index < cols + 4:
                return 4 + (device_index - cols)
            return None
        return device_index

    def draw(self, *, force: bool = False) -> None:
        if self.deck is None:
            return
        keys = self.keys()
        for view_index, key in enumerate(keys):
            device_index = self._view_to_device_key(view_index)
            progress = self._hold_progress(view_index)
            look = (key, progress, self._working == view_index)
            if force or self._drawn.get(device_index) != look:
                self.deck.set_key(device_index, key_image(key, progress=progress, working=self._working == view_index))
                self._drawn[device_index] = look
        for device_index, extra_key in self._grid_extra_keys().items():
            look = (extra_key, None, False)
            if force or self._drawn.get(device_index) != look:
                self.deck.set_key(device_index, key_image(extra_key))
                self._drawn[device_index] = look
        message = self._message[0] if self._message and self._message[1] > time.monotonic() else None
        colour = logic.driver(self.state)[1]
        lines = self._screen_lines()
        screen = (lines, colour, message)
        if force or screen != self._screen:
            self.deck.set_screen(screen_image(lines, colour, message))
            for touch in (TOUCH_PREVIOUS, TOUCH_NEXT):
                self.deck.set_touch_colour(touch, colour)
            self._screen = screen
        if self.deck.has_dials:
            cells = self._plus_cells()
            ts = (tuple(cells), message)
            if force or ts != self._touchscreen:
                self.deck.set_touchscreen(touchscreen_image(cells, message=message))
                self._touchscreen = ts

    def _hold_progress(self, index: int) -> float | None:
        if self._holding is None or self._holding[0] != index:
            return None
        _, key, began = self._holding
        return min((time.monotonic() - began) / key.hold_s, 1.0)

    def attach_deck(self, deck: Deck | None) -> None:
        self.deck = deck  # first: an unplugged deck must not be drawn on again
        self._stop_holding()  # an unplugged deck never sends the release
        self._pressed.clear()
        if self._running is not None:
            with contextlib.suppress(RuntimeError):  # no loop: nothing runs either
                asyncio.get_running_loop().create_task(self._stop_running("Deck unplugged: stopped"))
        self._drawn.clear()
        self._screen = None
        self._touchscreen = None
        self.draw(force=True)

    async def dial_turn(self, dial: int, value: int) -> None:
        """Handle a Stream Deck + rotary encoder turn (``value`` > 0 clockwise, < 0 counter-clockwise)."""
        delta = 1 if value > 0 else -1
        if dial == 3:
            self.mode = MODES[(MODES.index(self.mode) + delta) % len(MODES)]
            self.draw()
            return
        if self.mode != "eval" or self.eval_snapshot is None:
            if dial == 0:
                self.mode = MODES[(MODES.index(self.mode) + delta) % len(MODES)]
                self.draw()
            return
        snap = self.eval_snapshot
        if dial == 0:
            # Dial 1: Vibe score 1..5 on the running or latest editable trial
            await self._adjust_vibe(delta)
        elif dial == 1:
            # Dial 2: page through label banks when >3 labels
            labels = snap.tappable_labels()
            if len(labels) > 3:
                pages = max(1, (len(labels) + 1) // 2)
                snap.label_page = (snap.label_page + delta) % pages
                self.draw()
        elif dial == 2 and snap.phase() == "between":
            # Dial 3: toggle Scene Ready between trials
            await self._exec_eval_step({"command": "eval:toggle_scene_ready"})

    async def dial_push(self, dial: int) -> None:
        """Handle a Stream Deck + rotary encoder push or touch-strip tap on cell ``dial``."""
        if dial == 3:
            self.mode = "arms" if self.mode == "eval" else ("eval" if self.eval_snapshot is not None else "dagger")
            self.draw()
            return
        if self.mode != "eval" or self.eval_snapshot is None:
            return
        snap = self.eval_snapshot
        if dial == 0:
            # Push Dial 1: clear vibe score if set, else set neutral 3
            cur = snap.vibe_score()
            await self._set_vibe(None if cur is not None else 3)
        elif dial == 1:
            labels = snap.tappable_labels()
            if len(labels) > 3:
                snap.label_page = (snap.label_page + 1) % max(1, (len(labels) + 1) // 2)
                self.draw()
        elif dial == 2 and snap.phase() == "between":
            await self._exec_eval_step({"command": "eval:toggle_scene_ready"})

    async def _adjust_vibe(self, delta: int) -> None:
        snap = self.eval_snapshot
        if snap is None:
            return
        cur = snap.vibe_score()
        nxt = max(1, min(5, (0 if delta > 0 else 6) + delta)) if cur is None else max(1, min(5, cur + delta))
        await self._set_vibe(nxt)

    async def _set_vibe(self, score: int | None) -> None:
        snap = self.eval_snapshot
        if snap is None or self.eval_client is None:
            return
        target = snap.editable_trial()
        if target is None:
            self.show("Run or finish a trial to rate Vibe")
            return
        idx = int(target["index"])
        attempt = int(target.get("attempt") or 0)
        if attempt < 1:
            self.show("Start trial before rating Vibe")
            return
        key = f"{idx}:{attempt}"
        snap.local_vibe = score
        snap.local_vibe_key = key
        target["vibe_score"] = score
        self.draw()
        ok, resp = await self.eval_client.patch(
            f"/api/projects/{snap.project_id}/evaluations/{snap.evaluation_id}/trials/{idx}",
            {"attempt": attempt, "vibe_score": score},
        )
        if not ok:
            self.show(f"Vibe: {resp}")
            return
        if isinstance(resp, dict):
            target["vibe_score"] = resp.get("vibe_score")
        self.show(f"Vibe {score}/5 ({VIBE_NAMES[score][0]})" if score else "Vibe cleared")

    async def _exec_eval_step(self, step: dict[str, Any]) -> Ack:  # noqa: C901, PLR0911, PLR0912, PLR0915
        snap = self.eval_snapshot
        client = self.eval_client
        if snap is None or client is None:
            return Ack(False, "No active evaluation")
        cmd = str(step.get("command") or "")
        session_id = (self.state or {}).get("session_id")
        base = f"/api/projects/{snap.project_id}/evaluations/{snap.evaluation_id}"

        if cmd == "eval:toggle_scene_ready":
            key = snap.trial_key()
            if not key:
                return Ack(False, "No trial pending")
            if snap.is_scene_ready():
                snap.scene_ready = False
                snap.scene_ready_key = ""
                self.show("Scene unchecked")
            else:
                snap.scene_ready = True
                snap.scene_ready_key = key
                self.show("Scene ready")
            self.draw()
            return Ack(True)

        if cmd == "eval:next_label_page":
            snap.label_page += 1
            self.draw()
            return Ack(True)

        if cmd == "eval:cancel_move":
            self._move_cancelled = True
            snap.moving = False
            if self.requester is not None:
                await self.requester(logic.HOLD)
            self.draw()
            return Ack(True)

        trial = snap.current_trial()
        if trial is None:
            return Ack(False, "No trial in hand")
        idx = int(trial["index"])

        if cmd == "eval:go_start":
            if not session_id:
                return Ack(False, "No live session")
            self._move_cancelled = False
            snap.moving = True
            self.draw()
            if self.requester is not None and logic.control_type(self.state) == "teleop":
                await self.requester(logic.HOLD)
            ok_mv, mv = await client.post(
                f"{base}/trials/{idx}/reset-scene",
                {"session_id": session_id, "arm": True, "objects": False},
                timeout_s=30.0,
            )
            snap.moving = False
            self.draw()
            if self._move_cancelled:
                return Ack(False, "Move cancelled")
            return Ack(True) if ok_mv else Ack(False, str(mv))

        if cmd == "eval:rerun_prev":
            prev = snap.editable_trial()
            if prev is None:
                return Ack(False, "No previous trial to rerun")
            p_idx = int(prev["index"])
            p_att = int(prev.get("attempt") or 0)
            if p_att < 1:
                return Ack(False, "Previous trial has not run")
            ok_rs, rs = await client.post(f"{base}/trials/{p_idx}/reset", {"attempt": p_att}, timeout_s=30.0)
            if not ok_rs:
                return Ack(False, str(rs))
            snap.scene_ready = False
            snap.scene_ready_key = ""
            if (fresh := await client.refresh(snap.project_id, snap.evaluation_id)) is not None:
                snap.evaluation = fresh
            self.draw()
            return Ack(True)

        if cmd == "eval:start":
            if not session_id:
                return Ack(False, "No live session")
            self._move_cancelled = False
            # 1. Prepare (idempotent; gets fresh prepare_token)
            ok, prep = await client.post(f"{base}/trials/{idx}/prepare", {"session_id": session_id}, timeout_s=120.0)
            if not ok or not isinstance(prep, dict):
                return Ack(False, str(prep))
            token = str(prep.get("prepare_token") or "")
            # 2. Auto-move follower to saved start pose if scene has one
            _, scene = snap.trial_scene(trial)
            has_pose = bool(((scene or {}).get("start") or {}).get("joints"))
            if has_pose:
                snap.moving = True
                self.draw()
                if self.requester is not None and logic.control_type(self.state) == "teleop":
                    await self.requester(logic.HOLD)
                ok_mv, mv = await client.post(
                    f"{base}/trials/{idx}/reset-scene",
                    {"session_id": session_id, "arm": True, "objects": False},
                    timeout_s=30.0,
                )
                snap.moving = False
                self.draw()
                if self._move_cancelled:
                    return Ack(False, "Move cancelled")
                if not ok_mv:
                    return Ack(False, str(mv))
            # 3. Start trial
            ok_st, st = await client.post(
                f"{base}/trials/{idx}/start",
                {
                    "session_id": session_id,
                    "attempt": int(trial.get("attempt") or 0),
                    "request_id": client.new_request_id(),
                    "prepare_token": token,
                },
                timeout_s=45.0,
            )
            if not ok_st:
                return Ack(False, str(st))
            snap.scene_ready = False
            snap.scene_ready_key = ""
            if (fresh := await client.refresh(snap.project_id, snap.evaluation_id)) is not None:
                snap.evaluation = fresh
            self.draw()
            return Ack(True)

        if cmd == "eval:score":
            attempt = int((snap.evaluation.get("live") or {}).get("attempt") or trial.get("attempt") or 0)
            if attempt < 1:
                return Ack(False, "Trial not running")
            body: dict[str, Any] = {"result": step["result"], "attempt": attempt}
            vibe = snap.vibe_score()
            if vibe is not None:
                body["vibe_score"] = vibe
            ok, res = await client.post(f"{base}/trials/{idx}/result", body, timeout_s=60.0)
            if not ok:
                return Ack(False, str(res))
            if (fresh := await client.refresh(snap.project_id, snap.evaluation_id)) is not None:
                snap.evaluation = fresh
            self.draw()
            return Ack(True)

        if cmd == "eval:tally_item":
            attempt = int((snap.evaluation.get("live") or {}).get("attempt") or trial.get("attempt") or 0)
            if attempt < 1:
                return Ack(False, "Trial not running")
            outcome = "success" if step.get("outcome") == "success" else "fail"
            items = [*snap.trial_item_outcomes(trial), outcome]
            target = snap.trial_target_count(trial)
            if target is not None and len(items) >= target:
                # Reached target N: auto-finalize trial with these item outcomes
                items = items[:target]
                body_fin: dict[str, Any] = {"result": None, "attempt": attempt, "item_outcomes": items}
                vibe = snap.vibe_score()
                if vibe is not None:
                    body_fin["vibe_score"] = vibe
                ok, res = await client.post(f"{base}/trials/{idx}/result", body_fin, timeout_s=60.0)
                if not ok:
                    return Ack(False, str(res))
                if (fresh := await client.refresh(snap.project_id, snap.evaluation_id)) is not None:
                    snap.evaluation = fresh
                self.draw()
                return Ack(True)
            trial["item_outcomes"] = items
            self.draw()
            ok, res = await client.patch(
                f"{base}/trials/{idx}",
                {"attempt": attempt, "item_outcomes": items},
            )
            if not ok:
                return Ack(False, str(res))
            if isinstance(res, dict):
                trial["item_outcomes"] = res.get("item_outcomes", items)
            self.draw()
            return Ack(True)

        if cmd == "eval:finish_multi":
            attempt = int((snap.evaluation.get("live") or {}).get("attempt") or trial.get("attempt") or 0)
            if attempt < 1:
                return Ack(False, "Trial not running")
            items = snap.trial_item_outcomes(trial)
            body_done: dict[str, Any] = {"result": None, "attempt": attempt, "item_outcomes": items}
            vibe = snap.vibe_score()
            if vibe is not None:
                body_done["vibe_score"] = vibe
            ok, res = await client.post(f"{base}/trials/{idx}/result", body_done, timeout_s=60.0)
            if not ok:
                return Ack(False, str(res))
            if (fresh := await client.refresh(snap.project_id, snap.evaluation_id)) is not None:
                snap.evaluation = fresh
            self.draw()
            return Ack(True)

        if cmd == "eval:abort":
            attempt = int((snap.evaluation.get("live") or {}).get("attempt") or trial.get("attempt") or 0)
            if attempt < 1:
                return Ack(False, "Trial not running")
            ok, res = await client.post(
                f"{base}/trials/{idx}/abort",
                {"attempt": attempt, "session_id": session_id},
                timeout_s=60.0,
            )
            if not ok:
                return Ack(False, str(res))
            if (fresh := await client.refresh(snap.project_id, snap.evaluation_id)) is not None:
                snap.evaluation = fresh
            self.draw()
            return Ack(True)

        if cmd == "eval:toggle_label":
            target = snap.editable_trial()
            if target is None:
                return Ack(False, "No active or editable trial")
            t_idx = int(target["index"])
            attempt = int(
                ((snap.evaluation.get("live") or {}).get("attempt") if snap.phase() == "running" else None)
                or target.get("attempt")
                or 0
            )
            if attempt < 1:
                return Ack(False, "Start trial before tagging")
            lid = str(step["label_id"])
            on = bool(step["on"])
            ok, res = await client.patch(
                f"{base}/trials/{t_idx}",
                {
                    "attempt": attempt,
                    "add_label_ids": [lid] if on else [],
                    "remove_label_ids": [] if on else [lid],
                },
            )
            if not ok:
                return Ack(False, str(res))
            if isinstance(res, dict):
                target["label_ids"] = res.get("label_ids", target.get("label_ids"))
            self.draw()
            return Ack(True)

        return Ack(False, f"Unknown eval command {cmd}")

    async def _press_grid_extra(self, index: int) -> None:
        """Handle physical key presses on a 5x3+ grid deck (MK.2 / XL) outside the 8 view keys."""
        extra = self._grid_extra_keys().get(index)
        if extra is not None and extra.steps:
            step = extra.steps[0]
            cmd = str(step.get("command") or "")
            if cmd == "eval:vibe_delta":
                await self._adjust_vibe(int(step["delta"]))
            elif cmd == "deck:prev_mode":
                self.mode = MODES[(MODES.index(self.mode) - 1) % len(MODES)]
                self.draw()
            elif cmd == "deck:next_mode":
                self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
                self.draw()
            return
        if extra is not None and extra.reason:
            self.show(extra.reason)
            return
        if self.deck is None:
            return
        cols = self.deck.key_cols
        if 2 * cols <= index < 3 * cols:
            col = index - 2 * cols
            if col == 0:
                self.mode = MODES[(MODES.index(self.mode) - 1) % len(MODES)]
                self.draw()
            elif col == min(4, cols - 1):
                self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
                self.draw()
            else:
                self.show(" · ".join(self._screen_lines()))

    async def press(self, index: int) -> None:  # noqa: C901, PLR0911, PLR0912 - one early return per kind of key
        """What a key press does: switch the mode, start holding a key that needs it, or send its commands.

        Any other key pressed while one is held cancels the held one. HOLD works while another key's
        commands are on their way, even before the state says something drives.
        """
        if self.deck is not None and self.deck.is_grid_deck:
            mapped = self._device_to_view_key(index)
            if mapped is None:
                await self._press_grid_extra(index)
                return
            index = mapped
        self._pressed.add(index)
        self._presses += 1
        if self._holding is not None and self._holding[0] != index:
            self._stop_holding()
            self.show("Cancelled")
        if self._running is not None and self._running[0] != index:
            await self._stop_running("Stopped")
        if index == HOLD_KEY and self._lock.locked() and self.requester is not None:
            await self._hold_now()
            return
        if index in (TOUCH_PREVIOUS, TOUCH_NEXT):
            step = -1 if index == TOUCH_PREVIOUS else 1
            self.mode = MODES[(MODES.index(self.mode) + step) % len(MODES)]
            self.draw()
            return
        keys = self.keys()
        if index < len(keys) and (target_mode := keys[index].mode) is not None:
            self.mode = target_mode
            self.draw()
            return
        if self.mode != "eval" and index in MODE_KEYS:
            self.mode = MODE_KEYS[index]
            self.draw()
            return
        if index >= len(keys):
            self.show(" · ".join(self._screen_lines()))
            return
        key = keys[index]
        if key.steps is None:
            if key.label:
                self.show(f"{key.label.replace(chr(10), ' ')}: {key.reason}" if key.reason else "Nothing to do")
            return
        is_eval_key = all(str(s.get("command", "")).startswith(EVAL_ACTION_PREFIX) for s in key.steps)
        if not is_eval_key and self.requester is None:
            self.show("No Studio session")
            return
        if self._lock.locked():
            if any(s.get("command") == "eval:cancel_move" for s in key.steps):
                await self._exec_eval_step({"command": "eval:cancel_move"})
                return
            self.show("Still busy with the last key")
            return
        if key.hold_s > 0:
            self._start_holding(index, key)
            return
        await self._send(index, key)

    async def release(self, index: int) -> None:
        """Letting go of a key held to confirm, before its time, does nothing but say how to use it.

        Letting go of a hold-to-run key (HOME) stops what it runs.
        """
        if self.deck is not None and self.deck.is_grid_deck:
            mapped = self._device_to_view_key(index)
            if mapped is None:
                return
            index = mapped
        self._pressed.discard(index)
        if self._running is not None and self._running[0] == index:
            await self._stop_running("Let go: stopped")
            return
        if self._holding is None or self._holding[0] != index:
            return
        label = self._holding[1].label.replace("\n", " ")
        self._stop_holding()
        self.show(f"Hold {label} to confirm")

    def _start_holding(self, index: int, key: Key) -> None:
        self._stop_holding()
        if key.pressing:
            self.show(key.pressing)
        self._hold_press = self._presses
        self._holding = (index, key, time.monotonic())
        self._hold_task = asyncio.create_task(self._hold(index, key, self._generation))
        self.draw()

    def _stop_holding(self) -> None:
        if self._hold_task is not None and self._hold_task is not asyncio.current_task():
            self._hold_task.cancel()
        self._hold_task = None
        self._holding = None
        self.draw()

    def _still_means(self, index: int, key: Key, generation: int) -> bool:
        """Whether ``key`` at ``index`` would still send the same, in the same episode and session."""
        return generation == self._generation and self.keys()[index].steps == key.steps

    async def _hold(self, index: int, key: Key, generation: int) -> None:
        """Fill the key while it is held; at the end send its commands, if it still means the same."""
        began = time.monotonic()
        while time.monotonic() - began < key.hold_s:
            await asyncio.sleep(_HOLD_FRAME_S)
            if not self._still_means(index, key, generation):  # the episode or session changed under the finger
                self._stop_holding()
                self.show("Changed while held; nothing done")
                return
            self.draw()
        self._holding = None
        self._hold_task = None
        if self._lock.locked():  # never queued behind another key: it may change what this one would do
            self.draw()
            self.show("Busy; nothing done")
            return
        press = self._hold_press
        requester = self.requester
        if await self._send(index, key, generation) and key.repeat is not None:
            if index not in self._pressed or self._presses != press or self.requester is not requester:
                # Let go, another key, or another session while the first request was on its way.
                await self._send_hold("Stopped", requester)
                return
            self._running = (index, asyncio.create_task(self._run(index, key.repeat, requester)), requester)

    async def _run(self, index: int, steps: tuple[dict[str, Any], ...], requester: Requester | None) -> None:
        """Keep a hold-to-run key's work going while it stays down, on the session it started on.

        Stops when a request is refused, or when the companion follows another session.
        """
        while index in self._pressed and requester is not None and self.requester is requester:
            await asyncio.sleep(logic.HOME_REPEAT_S)
            if index not in self._pressed or self.requester is not requester:
                return
            for step in steps:
                ack = await requester(step)
                if not ack.ok:
                    self._running = None
                    self.show(ack.message or f"{step['command']} was refused")
                    return

    async def _stop_running(self, message: str) -> None:
        """Stop a hold-to-run key's work: no more requests, and HOLD."""
        running, self._running = self._running, None
        if running is None:
            return
        running[1].cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running[1]
        await self._send_hold(message, running[2])

    async def _send_hold(self, message: str, requester: Requester | None = None) -> None:
        """HOLD, on the session the stopped work was for (else the current one)."""
        requester = requester or self.requester
        if requester is None:
            return
        ack = await requester(logic.HOLD)
        self.show(message if ack.ok else (ack.message or "HOLD was refused"))

    async def _hold_now(self) -> None:
        """HOLD while another key's commands are on their way: stop sending them, and hold.

        When a driving command is still on its way, the HOLD sent after it (``_send``) says how it went.
        """
        self._cancel = True
        assert self.requester is not None  # noqa: S101 - checked by press
        ack = await self.requester(logic.HOLD)
        if not ack.ok:
            self.show(ack.message or "HOLD was refused")
        elif not self._lock.locked():
            self.show("Holding; the rest was not sent")

    async def _send(self, index: int, key: Key, generation: int | None = None) -> bool:
        """Send the key's commands in order until one is refused (or HOLD cancels the rest).

        Returns:
            Whether every command went through.
        """
        assert key.steps is not None  # noqa: S101 - checked by press
        requester = self.requester  # the session the key was pressed for, to the end
        async with self._lock:
            if generation is not None and not self._still_means(index, key, generation):
                self.show("Changed while held; nothing done")
                return False
            self.context.busy = True
            self._working = index
            self._cancel = False
            self.draw()
            try:
                for number, step in enumerate(key.steps):
                    if self._cancel:
                        return False
                    if str(step.get("command", "")).startswith(EVAL_ACTION_PREFIX):
                        ack = await self._exec_eval_step(step)
                    else:
                        if requester is None or self.requester is not requester:
                            self.show("The session changed; the rest was not sent")
                            return False
                        ack = await requester(step)
                    if self._cancel and _drives(step) and requester is not None:
                        # HOLD went out while this was on its way and may have landed first: hold again.
                        again = await requester(logic.HOLD)
                        self.show("Holding; the rest was not sent" if again.ok else (again.message or "HOLD refused"))
                        return False
                    if not ack.ok:
                        message = ack.message or f"{step['command']} was refused"
                        if number > 0 and key.steps[0].get("command") == "set_control":
                            message = f"{logic.driver(self.state)[0]}, not recording: {message}"
                        self.show(message)
                        return False
                if key.counts_correction:
                    self.context.corrections += 1
                if key.done:
                    self.show(key.done)
                return True
            finally:
                self.context.busy = False
                self._working = None
                self.draw()


def _drives(step: dict[str, Any]) -> bool:
    """Whether ``step`` can set something driving the follower (not a HOLD)."""
    if step.get("command") == "set_control":
        return step.get("control") is not None
    return step.get("command") in logic.DRIVING_COMMANDS


# -- the session, on its bus ---------------------------------------------------------------------------


def bus_requester(bus: Any) -> Requester:
    """Send a command the way the page's socket forwards it, and turn the reply into an ``Ack``."""
    from runtime_session.bus import BusRequestError, NoResponderError, command_key

    counter = itertools.count(1)

    async def send(command: dict[str, Any]) -> Ack:
        name = command["command"]
        payload = json.dumps({**command, "request_id": f"streamdeck-{next(counter)}"})
        try:
            await bus.request(command_key(name), payload, dict[str, Any], timeout=_REQUEST_TIMEOUT_S)
        except BusRequestError as error:
            return Ack(ok=False, message=error.message)
        except NoResponderError:
            return Ack(ok=False, message=f"Nothing can {name} right now")
        except TimeoutError:
            return Ack(ok=False, message=f"{name} did not finish in time")
        return Ack(ok=True)

    return send


async def follow_session(controller: Controller, session_id: str) -> None:
    """Follow ``session_id`` until cancelled, joining its bus again after a failure."""
    while True:
        try:
            await _follow_once(controller, session_id)
        except Exception:
            logger.exception("Lost runtime session {}; joining again", session_id)
        await asyncio.sleep(2)


async def _follow_once(controller: Controller, session_id: str) -> None:
    """Join ``session_id``'s bus and keep the controller in step with it until cancelled."""
    from runtime_session.bus import EVENTS, STATUSES, Bus, NoResponderError, command_key

    with Bus.join(session_id) as bus:
        events = bus.subscribe(EVENTS, dict[str, Any])
        statuses = bus.subscribe(STATUSES, dict[str, Any])
        state = None
        for _attempt in range(20):  # the join reaches the session's router in a moment
            try:
                reply = await bus.request(
                    command_key("get_state"), json.dumps({"command": "get_state"}), dict[str, Any], timeout=5
                )
                state = reply.get("data")
                break
            except (NoResponderError, TimeoutError):
                await asyncio.sleep(0.25)
        if state is None:
            logger.warning(
                "Session {} does not answer get_state (an older Studio?); waiting for its next change", session_id
            )
        controller.requester = bus_requester(bus)
        await controller.on_state(state)
        logger.info("Following runtime session {}", session_id)

        async def pump_events() -> None:
            while True:
                event = await events.next()
                if event.get("type") == "state":
                    await controller.on_state(event.get("data"))
                elif event.get("type") == "error":
                    controller.on_error(str(event.get("message", "Session error")))

        async def pump_statuses() -> None:
            while True:
                controller.on_status(await statuses.next())

        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(pump_events())
                tasks.create_task(pump_statuses())
        finally:
            controller.requester = None


def pick_session(sessions: list[dict[str, Any]], wanted: str | None) -> str | None:
    """The session named on the command line, else the newest one with an environment, else the newest."""
    if wanted:
        return wanted if any(session["session_id"] == wanted for session in sessions) else None
    ordered = sorted(sessions, key=lambda session: session.get("started_at") or "", reverse=True)
    with_environment = [session for session in ordered if session.get("environment_name")]
    chosen = next(iter(with_environment or ordered), None)
    return chosen["session_id"] if chosen else None


async def watch_sessions(base_url: str) -> Any:
    """Yield the list of live sessions on every change, reconnecting when Studio restarts."""
    from websockets.asyncio.client import connect

    url = base_url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/") + "/api/runtime/sessions/ws"
    while True:
        try:
            async with connect(url) as socket:
                async for raw in socket:
                    yield json.loads(raw).get("sessions", [])
        except Exception as error:
            logger.debug("Sessions socket: {}", error)
        yield []
        await asyncio.sleep(2)


def http_task_lookup(base_url: str) -> TaskLookup:
    """Default tasks from Studio's REST API, as the page reads them."""
    import httpx

    async def lookup(kind: str, identifier: str) -> str:
        try:
            async with httpx.AsyncClient(base_url=base_url, timeout=5) as client:
                if kind == "model":
                    model = (await client.get(f"/api/models/{identifier}")).json()
                    identifier = str((model.get("model") or model).get("dataset_id") or "")
                    if not identifier:
                        return ""
                dataset = (await client.get(f"/api/dataset/{identifier}")).json()
                return str(dataset.get("default_task") or "")
        except (httpx.HTTPError, ValueError, AttributeError) as error:
            logger.warning("Could not read the default task of {} {}: {}", kind, identifier, error)
            return ""

    return lookup


async def poll_evaluation(controller: Controller) -> None:
    """Keep the active evaluation snapshot synchronized with Studio's REST API (~0.4 s)."""
    while True:
        try:
            client = controller.eval_client
            state = controller.state
            if client is not None and state is not None:
                found = await client.find_for_session(state, project_id=controller.project_id)
                controller.set_eval_snapshot(found)
            elif controller.eval_snapshot is not None:
                controller.set_eval_snapshot(None)
        except Exception as error:
            logger.debug("Eval poll error: {}", error)
        await asyncio.sleep(0.4)


async def follow_sessions(controller: Controller, urls: list[str], wanted: str | None) -> None:
    """Follow the active session across one or more Studio URLs (e.g. :3000 and :3001).

    Whichever Studio instance has a live runtime session wins automatically, and ``eval_client`` +
    ``task_lookup`` switch to that instance's base URL.
    """
    latest_by_url: dict[str, list[dict[str, Any]]] = {u: [] for u in urls}
    changed = asyncio.Event()

    async def watcher(url: str) -> None:
        async for sessions in watch_sessions(url):
            latest_by_url[url] = sessions
            changed.set()

    current: tuple[str, str, asyncio.Task[None]] | None = None
    async with asyncio.TaskGroup() as tasks:
        for u in urls:
            tasks.create_task(watcher(u))
        while True:
            await changed.wait()
            changed.clear()
            # Combine sessions across all Studio URLs, remembering which URL owns each session
            combined: list[tuple[str, dict[str, Any]]] = [
                (url, sess) for url, sess_list in latest_by_url.items() for sess in sess_list
            ]
            chosen_id = pick_session([s for _, s in combined], wanted)
            chosen_pair = next(((u, s) for u, s in combined if s.get("session_id") == chosen_id), None)
            chosen_url = chosen_pair[0] if chosen_pair else None
            chosen_summary = chosen_pair[1] if chosen_pair else None
            if current is not None and (current[0] != chosen_id or current[1] != chosen_url or current[2].done()):
                current[2].cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await current[2]
                current = None
                controller.set_eval_snapshot(None)
                await controller.on_session_summary(None)
                await controller.on_state(None)
            if chosen_id is not None and chosen_url is not None and current is None:
                controller.task_lookup = http_task_lookup(chosen_url)
                controller.eval_client = EvalClient(chosen_url)
                await controller.on_session_summary(chosen_summary)
                logger.info("Following session {} on {}", chosen_id, chosen_url)
                current = (chosen_id, chosen_url, asyncio.create_task(follow_session(controller, chosen_id)))


# -- the hardware ------------------------------------------------------------------------------------------


class HardwareDeck:
    """A Stream Deck device (Neo, Stream Deck +, MK.2 / Original 15-key, XL) behind the ``Deck`` protocol."""

    def __init__(self, device: Any) -> None:
        self.device = device
        layout = device.key_layout() if hasattr(device, "key_layout") else (2, 4)
        self._rows, self._cols = int(layout[0]), int(layout[1])

    @property
    def has_dials(self) -> bool:
        return bool(getattr(self.device, "DIAL_COUNT", 0))

    @property
    def key_rows(self) -> int:
        return self._rows

    @property
    def key_cols(self) -> int:
        return self._cols

    @property
    def is_grid_deck(self) -> bool:
        """True for 5x3+ plain key grids without a dedicated LCD strip or touch keys (MK.2, Original, XL)."""
        has_strip = bool(getattr(self.device, "SCREEN_PIXEL_WIDTH", 0)) or bool(
            getattr(self.device, "TOUCHSCREEN_PIXEL_WIDTH", 0)
        )
        has_touch = bool(getattr(self.device, "TOUCH_KEY_COUNT", 0))
        return not has_strip and not has_touch and not self.has_dials and self._rows >= 3 and self._cols >= 5

    def set_key(self, index: int, image: Image.Image) -> None:
        from StreamDeck.ImageHelpers import PILHelper  # pyrefly: ignore[missing-import]

        with self.device:
            if index < self.device.key_count():
                scaled = PILHelper.create_scaled_key_image(self.device, image)
                self.device.set_key_image(index, PILHelper.to_native_key_format(self.device, scaled))

    def set_screen(self, image: Image.Image) -> None:
        from PIL import Image as PilImage
        from StreamDeck.ImageHelpers import PILHelper  # pyrefly: ignore[missing-import]

        with self.device:
            width = getattr(self.device, "SCREEN_PIXEL_WIDTH", None)
            if hasattr(self.device, "set_screen_image") and width:
                self.device.set_screen_image(PILHelper.to_native_screen_format(self.device, image))
                return
            if not self.is_grid_deck:
                return
            # On MK.2 / Original 15-key / XL: slice the info bar cleanly across 5 keys of row 3 (indices 2*cols .. +4)
            key_fmt = self.device.key_image_format()
            kw, kh = int(key_fmt["size"][0]), int(key_fmt["size"][1])
            n_tiles = min(5, self._cols)
            bar = image.resize((kw * n_tiles, kh), PilImage.Resampling.LANCZOS)
            row3_start = 2 * self._cols
            for col in range(n_tiles):
                tile = bar.crop((col * kw, 0, (col + 1) * kw, kh))
                self.device.set_key_image(row3_start + col, PILHelper.to_native_key_format(self.device, tile))

    def set_touchscreen(self, image: Image.Image) -> None:
        from StreamDeck.ImageHelpers import PILHelper  # pyrefly: ignore[missing-import]

        with self.device:
            width = getattr(self.device, "TOUCHSCREEN_PIXEL_WIDTH", 0)
            height = getattr(self.device, "TOUCHSCREEN_PIXEL_HEIGHT", 0)
            if hasattr(self.device, "set_touchscreen_image") and width and height:
                native = PILHelper.to_native_touchscreen_format(self.device, image)
                self.device.set_touchscreen_image(native, 0, 0, width, height)

    def set_touch_colour(self, index: int, colour: str) -> None:
        value = colour.lstrip("#")
        with self.device, contextlib.suppress(IndexError, ValueError, AttributeError, TypeError):
            if getattr(self.device, "TOUCH_KEY_COUNT", 0):
                self.device.set_key_color(index, int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


async def keep_deck(controller: Controller, brightness: int) -> None:  # noqa: C901, PLR0915
    """Open the first Stream Deck with keys, draw on it, and open it again after it is unplugged."""
    from StreamDeck.DeviceManager import DeviceManager  # pyrefly: ignore[missing-import]

    loop = asyncio.get_running_loop()
    warned = False
    while True:
        try:
            decks = [deck for deck in DeviceManager().enumerate() if deck.is_visual()]
        except Exception as error:
            if not warned:
                logger.error("Cannot look for a Stream Deck: {} (sudo apt install libhidapi-libusb0)", error)
                warned = True
            await asyncio.sleep(30)
            continue
        if not decks:
            if not warned:
                logger.info("No Stream Deck found; waiting for one")
                warned = True
            await asyncio.sleep(2)
            continue
        device = decks[0]
        try:
            device.open()
            device.reset()
            device.set_brightness(brightness)
        except Exception as error:
            logger.warning("Cannot open the Stream Deck: {} (is the udev rule in? see CES2027.md)", error)
            await asyncio.sleep(5)
            continue
        dials = getattr(device, "DIAL_COUNT", 0)
        logger.info("Stream Deck {} opened ({} keys, {} dials)", device.deck_type(), device.key_count(), dials)
        warned = False

        def on_key(_device: Any, key: int, pressed: bool) -> None:  # the deck's reader thread
            asyncio.run_coroutine_threadsafe(_press(controller, key, pressed=pressed), loop)

        device.set_key_callback(on_key)

        if hasattr(device, "set_dial_callback") and dials:

            def on_dial(_device: Any, dial: int, event: Any, value: Any) -> None:
                name = getattr(event, "name", str(event)).upper()
                if name == "TURN":
                    asyncio.run_coroutine_threadsafe(_dial_turn(controller, dial, int(value)), loop)
                elif name == "PUSH" and value:
                    asyncio.run_coroutine_threadsafe(_dial_push(controller, dial), loop)

            device.set_dial_callback(on_dial)

        touch_width = getattr(device, "TOUCHSCREEN_PIXEL_WIDTH", None)
        if hasattr(device, "set_touchscreen_callback") and bool(touch_width):

            def on_touch(_device: Any, event: Any, value: Any) -> None:
                name = getattr(event, "name", str(event)).upper()
                if name == "SHORT" and isinstance(value, dict) and "x" in value:
                    cell = min(3, max(0, int(value["x"]) // 200))
                    asyncio.run_coroutine_threadsafe(_dial_push(controller, cell), loop)

            device.set_touchscreen_callback(on_touch)

        controller.attach_deck(HardwareDeck(device))
        try:
            while device.connected():
                await asyncio.sleep(1)
                controller.draw()  # lets an expired message go
        finally:
            controller.attach_deck(None)
            with contextlib.suppress(Exception):
                device.close()
            logger.info("Stream Deck disconnected; waiting for it")


async def _press(controller: Controller, key: int, *, pressed: bool) -> None:
    try:
        await (controller.press(key) if pressed else controller.release(key))
    except Exception:
        logger.exception("Key {} failed", key)
        controller.show("That key failed; see the log")


async def _dial_turn(controller: Controller, dial: int, value: int) -> None:
    try:
        await controller.dial_turn(dial, value)
    except Exception:
        logger.exception("Dial {} turn failed", dial)
        controller.show("Dial failed; see log")


async def _dial_push(controller: Controller, dial: int) -> None:
    try:
        await controller.dial_push(dial)
    except Exception:
        logger.exception("Dial {} push failed", dial)
        controller.show("Dial failed; see log")


async def main(base_urls: str | list[str], session: str | None, brightness: int) -> None:
    """Run the deck, session follower(s), and evaluation poller side by side."""
    urls = [base_urls] if isinstance(base_urls, str) else list(base_urls)
    primary = urls[0]
    controller = Controller(ModelControls(), http_task_lookup(primary), EvalClient(primary))
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(keep_deck(controller, brightness))
        tasks.create_task(follow_sessions(controller, urls, session))
        tasks.create_task(poll_evaluation(controller))
