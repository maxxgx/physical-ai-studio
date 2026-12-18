"""Evaluation mode support for Stream Deck Neo & Stream Deck + (keys + Vibe score dial + touch strip).

Talks directly to Studio's Evaluation REST API so trial preparation, auto-reset to start pose,
starting, live colored one-tap labels, Vibe score (1-5 via Stream Deck + Dial 1), scoring
(Success / Fail), and aborting stay 100% synchronized with the browser Run page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import httpx

from streamdeck_companion.logic import CORRECTING, DISABLED, DISCARD, HOLDING, POLICY, SAVE, Key

LABEL_HEX: dict[str, str] = {
    "blue": "#378ef0",
    "orange": "#e68619",
    "purple": "#b06cf5",
    "teal": "#1db5a6",
    "red": "#e34850",
    "green": "#26ab66",
    "yellow": "#d8b400",
    "gray": "#8e99a8",
}

VIBE_NAMES: dict[int, tuple[str, str]] = {
    1: ("Rough", "#e34850"),
    2: ("Hesitant", "#e68619"),
    3: ("Okay", "#d8b400"),
    4: ("Good", "#378ef0"),
    5: ("Smooth", "#26ab66"),
}

EVAL_ACTION_PREFIX = "eval:"
"""Synthetic command prefix handled by the Evaluation REST bridge instead of the Zenoh session bus."""


@dataclass
class EvalSnapshot:
    """What the companion knows about the active evaluation for the current runtime session."""

    project_id: str
    evaluation_id: str
    evaluation: dict[str, Any]
    scene_ready: bool = False
    scene_ready_key: str = ""
    label_page: int = 0
    moving: bool = False
    prepare_token: str | None = None
    prepare_key: str = ""
    """``trial_index:attempt`` for which ``prepare_token`` is valid."""
    local_vibe: int | None = None
    """Buffered Vibe score if turned just before or during a trial."""
    local_vibe_key: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def current_trial(self) -> dict[str, Any] | None:
        trials = self.evaluation.get("trials") or []
        live = self.evaluation.get("live")
        if isinstance(live, dict):
            idx = live.get("index")
            if isinstance(idx, int) and 0 <= idx < len(trials):
                return trials[idx]
        cur = self.evaluation.get("current_trial")
        if isinstance(cur, int) and 0 <= cur < len(trials):
            return trials[cur]
        nxt = self.evaluation.get("next_trial")
        if isinstance(nxt, int) and 0 <= nxt < len(trials):
            return trials[nxt]
        return None

    def phase(self) -> str:
        """Current phase: moving, running, stopped, starting, stopping, saving, between, or finished."""
        if self.moving:
            return "moving"
        live = self.evaluation.get("live")
        if isinstance(live, dict):
            p = str(live.get("phase") or "")
            if p in {"starting", "running", "stopping", "saving"}:
                return p
        trial = self.current_trial()
        if trial is None:
            return "finished"
        status = str(trial.get("status") or "")
        if status == "running":
            return "running"
        if status == "stopped":
            return "stopped"
        return "between"

    def trial_key(self) -> str:
        trial = self.current_trial()
        if trial is None:
            return ""
        return f"{trial.get('index')}:{trial.get('attempt', 0)}"

    def is_scene_ready(self) -> bool:
        key = self.trial_key()
        return bool(key) and self.scene_ready and self.scene_ready_key == key

    def editable_trial(self) -> dict[str, Any] | None:
        """The running trial, or the latest ended editable trial (for Vibe/label/rerun)."""
        trial = self.current_trial()
        if trial is not None and self.phase() == "running":
            return trial
        ended = [
            t
            for t in (self.evaluation.get("trials") or [])
            if t.get("editable") and t.get("status") in {"stopped", "scored"} and t.get("ended_at")
        ]
        if ended:
            return max(ended, key=lambda t: str(t.get("ended_at") or ""))
        for t in reversed(self.evaluation.get("trials") or []):
            if t.get("editable"):
                return t
        return None

    def tappable_labels(self) -> list[dict[str, Any]]:
        return [lbl for lbl in (self.evaluation.get("labels") or []) if lbl.get("builtin") != "timeout"]

    def trial_model_name(self, trial: dict[str, Any] | None) -> str:
        if trial is None:
            return ""
        mid = trial.get("model_id")
        for m in self.evaluation.get("models") or []:
            if m.get("model_id") == mid:
                return str(m.get("name") or "")
        return ""

    def trial_scene(self, trial: dict[str, Any] | None) -> tuple[int, dict[str, Any] | None]:
        if trial is None:
            return 0, None
        sid = trial.get("scene_id")
        for i, s in enumerate(self.evaluation.get("scenes") or []):
            if s.get("id") == sid:
                return i + 1, s
        return 0, None

    def vibe_score(self) -> int | None:
        target = self.editable_trial()
        if target is None:
            return None
        val = target.get("vibe_score")
        if isinstance(val, int) and 1 <= val <= 5:
            return val
        key = f"{target.get('index')}:{target.get('attempt', 0)}"
        return self.local_vibe if self.local_vibe_key == key else None

    def is_multi_eval(self) -> bool:
        return isinstance(self.evaluation.get("multi_eval"), dict)

    def trial_target_count(self, trial: dict[str, Any] | None) -> int | None:
        me = self.evaluation.get("multi_eval")
        if not isinstance(me, dict):
            return None
        sid = str((trial or {}).get("scene_id") or "")
        scene_counts = me.get("scene_counts")
        if isinstance(scene_counts, dict) and sid in scene_counts and isinstance(scene_counts[sid], int):
            return int(scene_counts[sid])
        tc = me.get("target_count")
        return int(tc) if isinstance(tc, int) else None

    def trial_item_outcomes(self, trial: dict[str, Any] | None) -> list[str]:
        raw = (trial or {}).get("item_outcomes")
        if not isinstance(raw, list):
            return []
        return [str(o) for o in raw if o in {"success", "fail"}]


def _label_row_keys(snapshot: EvalSnapshot, target_trial: dict[str, Any] | None) -> list[Key]:
    """Three bottom-row keys (indices 4, 5, 6) for one-tap colored labels.

    Active when ``target_trial`` is running or still editable; shown as a dimmed preview otherwise.
    """
    labels = snapshot.tappable_labels()
    carried = set((target_trial or {}).get("label_ids") or [])
    can_toggle = target_trial is not None and int(target_trial.get("attempt") or 0) >= 1
    n_labels = len(labels)
    if n_labels <= 3:
        page_labels = labels[:3]
        has_more = False
        pages = 1
    else:
        pages = (n_labels + 1) // 2
        page = snapshot.label_page % max(1, pages)
        page_labels = labels[page * 2 : page * 2 + 2]
        has_more = True

    row: list[Key] = []
    for lbl in page_labels:
        lid = str(lbl.get("id") or "")
        name = str(lbl.get("name") or "")[:12]
        colour = LABEL_HEX.get(str(lbl.get("color") or "blue"), "#378ef0")
        is_on = lid in carried
        if can_toggle:
            row.append(
                Key(
                    name,
                    colour,
                    ({"command": "eval:toggle_label", "label_id": lid, "on": not is_on},),
                    icon="check" if is_on else "",
                    live=is_on,
                    detail="ON" if is_on else "tag",
                )
            )
        else:
            row.append(Key(name, DISABLED, reason="Start a trial to tag labels"))
    while len(row) < (2 if has_more else 3):
        row.append(Key("", DISABLED))
    if has_more:
        row.append(
            Key(
                "MORE",
                HOLDING,
                ({"command": "eval:next_label_page"},),
                detail=f"{(snapshot.label_page % pages) + 1}/{pages}",
            )
        )
    return row


def eval_keys(snapshot: EvalSnapshot | None, state: dict[str, Any] | None) -> list[Key]:  # noqa: PLR0911
    """The 8 Stream Deck keys for EVAL mode (same layout on Neo and Stream Deck +).

    Row 1 (between): [ START / MOVE+GO ] [ SCENE RDY ] [ --- ]        [ HOLD ]
    Row 1 (running): [ T08 Running ]     [ SUCCESS ]   [ FAIL ]       [ HOLD ]
    Row 2 (always):  [ LABEL 1 ]         [ LABEL 2 ]   [ LABEL 3/MORE][ ARMS / ABORT ]
    """
    hold = Key(
        "HOLD",
        HOLDING,
        ({"command": "set_control", "control": None},),
        icon="pause",
        done="Holding",
    )
    arms_tab = Key("ARMS", DISABLED, mode="arms")

    if snapshot is None or state is None:
        empty = Key("", DISABLED)
        wait = Key("EVAL", DISABLED, reason="Open an evaluation Run page in Studio")
        return [wait, empty, empty, hold, empty, empty, empty, arms_tab]

    phase = snapshot.phase()
    trial = snapshot.current_trial()

    if phase == "moving":
        cancel = Key("STOP", CORRECTING, ({"command": "eval:cancel_move"},), icon="stop", done="Move cancelled")
        moving = Key("MOVING", HOLDING, icon="robot", live=True, detail="start pose")
        empty = Key("", DISABLED)
        return [moving, empty, empty, cancel, empty, empty, empty, cancel]

    if phase in {"running", "stopped"} and trial is not None:
        row2_labels = _label_row_keys(snapshot, trial)
        idx = int(trial.get("index", 0))
        if snapshot.is_multi_eval():
            items = snapshot.trial_item_outcomes(trial)
            ok_count = sum(o == "success" for o in items)
            target = snapshot.trial_target_count(trial)
            tally = f"{ok_count}/{target}" if target is not None else f"{ok_count}/{len(items)}"
            finish_key = Key(
                "FINISH",
                POLICY,
                ({"command": "eval:finish_multi"},),
                icon="check",
                live=phase == "running",
                detail=tally,
                done=f"Saved · {tally}",
            )
            return [
                finish_key,
                Key(
                    "+1 OK",
                    SAVE,
                    ({"command": "eval:tally_item", "outcome": "success"},),
                    icon="check",
                    detail=tally,
                    done="+1 Success",
                ),
                Key(
                    "+1 FAIL",
                    CORRECTING,
                    ({"command": "eval:tally_item", "outcome": "fail"},),
                    icon="cross",
                    detail=f"{len(items) - ok_count} fail",
                    done="+1 Fail",
                ),
                hold,
                *row2_labels,
                Key("ABORT", DISCARD, ({"command": "eval:abort"},), icon="stop", hold_s=0.5, done="Aborted (unscored)")
                if phase == "running"
                else arms_tab,
            ]
        return [
            Key(
                f"T{idx + 1:02d}",
                POLICY if phase == "running" else HOLDING,
                icon="robot",
                live=phase == "running",
                detail="Running" if phase == "running" else "Score it",
            ),
            Key(
                "SUCCESS",
                SAVE,
                ({"command": "eval:score", "result": "success"},),
                icon="check",
                done="Saved · Success",
            ),
            Key("FAIL", CORRECTING, ({"command": "eval:score", "result": "fail"},), icon="cross", done="Saved · Fail"),
            hold,
            *row2_labels,
            Key("ABORT", DISCARD, ({"command": "eval:abort"},), icon="stop", hold_s=0.5, done="Aborted (unscored)")
            if phase == "running"
            else arms_tab,
        ]

    if phase in {"starting", "stopping", "saving"}:
        busy = Key(phase.upper(), HOLDING, icon="robot", live=True)
        empty = Key("", DISABLED)
        return [busy, empty, empty, hold, *_label_row_keys(snapshot, snapshot.editable_trial()), arms_tab]

    if phase == "finished" or trial is None:
        done = Key("DONE", SAVE, icon="check", reason="All trials finished")
        empty = Key("", DISABLED)
        return [done, empty, empty, hold, *_label_row_keys(snapshot, snapshot.editable_trial()), arms_tab]

    # Between trials: key 2 (index 2) is GO START (smooth move to scene start pose),
    # and bottom keys 4..6 are one-tap labels for the previous/editable trial.
    idx = int(trial.get("index", 0))
    ready = snapshot.is_scene_ready()
    scene_num, scene = snapshot.trial_scene(trial)
    has_pose = bool(((scene or {}).get("start") or {}).get("joints"))
    start_key = (
        Key(
            "MOVE+GO" if has_pose else "START",
            SAVE,
            ({"command": "eval:start"},),
            icon="play",
            detail=f"T{idx + 1:02d}",
            done=f"Started T{idx + 1:02d}",
        )
        if ready
        else Key("START", DISABLED, icon="play", reason="Press SCENE RDY first")
    )
    scene_key = Key(
        "SCENE RDY",
        SAVE if ready else HOLDING,
        ({"command": "eval:toggle_scene_ready"},),
        icon="check" if ready else "",
        live=ready,
        detail=f"Scene {scene_num}" if scene_num else ("Ready" if ready else "Press"),
    )
    go_start_key = (
        Key(
            "GO START",
            HOLDING,
            ({"command": "eval:go_start"},),
            icon="home",
            detail=f"S{scene_num}" if scene_num else "Pose",
            done="At start pose",
        )
        if has_pose
        else Key("GO START", DISABLED, icon="home", reason="Scene has no saved start pose")
    )
    prev_trial = snapshot.editable_trial()
    rerun_key = (
        Key(
            f"RERUN T{int(prev_trial['index']) + 1:02d}",
            DISCARD,
            ({"command": "eval:rerun_prev"},),
            icon="stop",
            hold_s=0.6,
            detail="Hold",
            done=f"Re-running T{int(prev_trial['index']) + 1:02d}",
        )
        if prev_trial is not None
        else arms_tab
    )
    return [start_key, scene_key, go_start_key, hold, *_label_row_keys(snapshot, prev_trial), rerun_key]


def eval_screen_lines(snapshot: EvalSnapshot | None, state: dict[str, Any] | None) -> tuple[str, str]:  # noqa: PLR0911
    """Two-line status text for the Neo info screen in EVAL mode."""
    if state is None:
        return ("EVAL · No session", "Open Evaluate Run page")
    if snapshot is None:
        return ("EVAL · Waiting", "No active evaluation found")
    phase = snapshot.phase()
    trial = snapshot.current_trial()
    total = len(snapshot.evaluation.get("trials") or [])
    if trial is None:
        scored = snapshot.evaluation.get("n_scored", 0)
        return ("EVAL · Finished", f"{scored}/{total} scored")
    idx = int(trial.get("index", 0)) + 1
    model = snapshot.trial_model_name(trial)
    vibe = snapshot.vibe_score()
    vibe_txt = f" · Vibe {vibe}/5" if vibe else ""
    if phase == "moving":
        return (f"EVAL · T{idx:02d}/{total}", "Moving arm to start pose…")
    if phase == "running":
        if snapshot.is_multi_eval():
            items = snapshot.trial_item_outcomes(trial)
            ok_count = sum(o == "success" for o in items)
            target = snapshot.trial_target_count(trial)
            tally = f"{ok_count}/{target}" if target is not None else f"{ok_count}/{len(items)}"
            return (f"EVAL · T{idx:02d}/{total} · {tally}", f"{model[:18]}{vibe_txt}")
        return (f"EVAL · T{idx:02d}/{total} · REC", f"{model[:18]}{vibe_txt}")
    scene_num, _ = snapshot.trial_scene(trial)
    ready = "Ready" if snapshot.is_scene_ready() else "Press SCENE RDY"
    return (f"EVAL · T{idx:02d}/{total} · S{scene_num}", f"{ready}{vibe_txt}")


class EvalClient:
    """Polls the active evaluation for a runtime session and executes Eval REST actions."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    async def find_for_session(  # noqa: PLR0911
        self, session_state: dict[str, Any] | None, *, project_id: str | None = None
    ) -> tuple[str, str, dict[str, Any]] | None:
        """Locate the evaluation whose dataset or environment matches the live session."""
        if not session_state:
            return None
        pid = project_id or session_state.get("project_id")
        if not pid:
            return None
        session_id = session_state.get("session_id")
        dataset_id = (session_state.get("dataset") or {}).get("dataset_id")
        env_id = (session_state.get("environment") or {}).get("environment_id")
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=5.0) as client:
                resp = await client.get(f"/api/projects/{pid}/evaluations")
                if resp.status_code != 200:
                    return None
                evals = resp.json()
                if not isinstance(evals, list) or not evals:
                    return None
                # Prefer exact dataset match, then newest unfinished evaluation on the same environment
                ordered = sorted(
                    evals,
                    key=lambda e: str(e.get("started_at") or e.get("created_at") or ""),
                    reverse=True,
                )
                chosen = None
                if dataset_id:
                    chosen = next((e for e in ordered if e.get("dataset_id") == dataset_id), None)
                if chosen is None:
                    chosen = next(
                        (
                            e
                            for e in ordered
                            if e.get("status") != "finished" and (not env_id or e.get("environment_id") == env_id)
                        ),
                        None,
                    )
                if chosen is None:
                    return None
                eid = str(chosen["id"])
                full = await client.get(f"/api/projects/{pid}/evaluations/{eid}")
                if full.status_code != 200:
                    return None
                data = full.json()
                live = data.get("live")
                if (
                    isinstance(live, dict)
                    and live.get("session_id")
                    and session_id
                    and live["session_id"] != session_id
                ):
                    return None
                return str(pid), eid, data
        except (httpx.HTTPError, ValueError, KeyError):
            return None

    async def refresh(self, project_id: str, evaluation_id: str) -> dict[str, Any] | None:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=5.0) as client:
                resp = await client.get(f"/api/projects/{project_id}/evaluations/{evaluation_id}")
                return resp.json() if resp.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    async def post(self, path: str, body: dict[str, Any], *, timeout_s: float = 60.0) -> tuple[bool, Any]:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s) as client:
                resp = await client.post(path, json=body)
                data = resp.json() if resp.content else {}
                if 200 <= resp.status_code < 300:
                    return True, data
                msg = data.get("message") or data.get("detail") or f"HTTP {resp.status_code}"
                return False, str(msg)
        except (httpx.HTTPError, ValueError) as exc:
            return False, str(exc)

    async def patch(self, path: str, body: dict[str, Any], *, timeout_s: float = 15.0) -> tuple[bool, Any]:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s) as client:
                resp = await client.patch(path, json=body)
                data = resp.json() if resp.content else {}
                if 200 <= resp.status_code < 300:
                    return True, data
                msg = data.get("message") or data.get("detail") or f"HTTP {resp.status_code}"
                return False, str(msg)
        except (httpx.HTTPError, ValueError) as exc:
            return False, str(exc)

    @staticmethod
    def new_request_id() -> str:
        return uuid4().hex
