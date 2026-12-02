"""What each Stream Deck key shows and sends in each state of a runtime session, without the deck or the bus.

The sequences and the readiness checks mirror the Studio pages, so a key does what the page's button
or pedal does: DAgger mode (``dagger-mode.tsx``), the human-in-the-loop inference panel
(``inference-mode.tsx``) and record mode (``record-mode.tsx``). Everything here reads the session
state as the JSON the session publishes, so this module needs neither the bus nor the deck.

Layout of the Stream Deck Neo (two rows of four keys, the info screen between two touch keys). The
top row keeps one meaning in every mode, so a hand finds it without looking twice:

    [  GO  ] [ SAVE ] [ DISCARD ] [  HOLD  ]   GO: start / take over / run, SAVE: keep it,
    [ SETUP] [DAGGER] [   HiL   ] [ RECORD ]   DISCARD: hold the key to throw it away
    (touch: previous mode)  screen  (touch: next mode)

SETUP is the one extra each mode needs: the leader on in RECORD, the model back on after a HiL
interruption. The screen says who drives and what records; the touch keys light in the driver's colour.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

POLICY = "#f5c400"
"""The model drives (yellow, dark ink), as the DAgger page's edge."""
CORRECTING = "#dc2626"
"""The operator drives and an episode records (red, as any recorder)."""
HOLDING = "#2563eb"
"""The follower holds, or the operator drives without recording."""
SAVE = "#16a34a"
"""Keep what was recorded."""
DISCARD = "#ea580c"
"""Throw the episode away (orange, not the recorder's red); the key fills while it is held."""
DISABLED = "#14171c"
"""A key that does nothing now: dimmed; a press says why on the screen."""
NEUTRAL = "#aab4c0"
"""Information, not an action (the episode clock on GO while it records)."""

TELEOP_CONTROL: dict[str, Any] = {"type": "teleop", "hz": 100, "grace_s": 2}
"""What the robot cell's teleop switch and DAgger's take over send."""
HOLD: dict[str, Any] = {"command": "set_control", "control": None}
DISCARD_HOLD_S = 0.8
"""How long the discard key must be held before it throws the episode away."""

Mode = Literal["dagger", "hil", "record"]
MODES: tuple[Mode, ...] = ("dagger", "hil", "record")
MODE_LABELS: dict[Mode, str] = {"dagger": "DAGGER", "hil": "HiL", "record": "RECORD"}

State = Mapping[str, Any]
Statuses = Mapping[str, Mapping[str, Any]]

GO_KEY = 0
SAVE_KEY = 1
DISCARD_KEY = 2
HOLD_KEY = 3
SETUP_KEY = 4
ACTION_KEYS = (GO_KEY, SAVE_KEY, DISCARD_KEY)
MODE_KEYS: dict[int, Mode] = {5: "dagger", 6: "hil", 7: "record"}
TOUCH_PREVIOUS = 8
TOUCH_NEXT = 9
SHORT_TAKE_S = 2.0
"""A take shorter than this saves only when SAVE is held, as a slip of the hand right after START would be."""


@dataclass(frozen=True)
class Key:
    """One key: what it shows and, when it can act, the commands it sends in order."""

    label: str
    colour: str
    steps: tuple[dict[str, Any], ...] | None = None
    """The commands, sent one after another until one is refused; ``None`` when the key does nothing now."""
    reason: str = ""
    """Why it does nothing now, shown on the screen when pressed."""
    icon: str = ""
    """The icon's name in :data:`streamdeck_companion.icons.ICONS`; none: the label alone."""
    mode: Mode | None = None
    """A mode key: the mode it switches to."""
    selected: bool = False
    counts_correction: bool = False
    """An accepted DAgger correction, counted on the screen like the page counts it."""
    hold_s: float = 0.0
    """Seconds the key must be held before it acts (discard); 0 acts on the press."""
    detail: str = ""
    """A small line under the label (the episode clock)."""
    live: bool = False
    """Shows something running (GO while an episode records): drawn lit, though it does nothing."""
    done: str = ""
    """What the screen says once the key's commands went through (``Saved``), if anything."""

    @property
    def enabled(self) -> bool:
        return self.steps is not None or self.mode is not None


@dataclass
class Context:
    """What the keys need besides the session state."""

    model_task: str = ""
    """The default task of the loaded model's dataset, as the DAgger page's task field starts."""
    dataset_task: str = ""
    """The default task of the loaded dataset, as the record page's task field starts."""
    model_control: dict[str, Any] | None = None
    """The last model control seen in this session (or saved for this model): how to run the model again."""
    busy: bool = False
    """A key's commands are still being sent; every key but HOLD refuses a press until they are."""
    corrections: int = field(default=0)
    recording_s: float | None = None
    """Seconds the open episode has recorded, as the companion saw it start; ``None`` when none is open."""


def failure_of(statuses: Statuses, component: str) -> str | None:
    """A failed part's error, as ``failureOf`` on the page."""
    status = statuses.get(component)
    if status is not None and status.get("state") == "failed":
        return status.get("error") or "Failed"
    return None


def control_type(state: State | None) -> str | None:
    """What drives the follower: ``model``, ``teleop``, ``hil``, ``autopilot`` or ``None``."""
    control = (state or {}).get("control")
    return control.get("type") if control else None


def is_recording(state: State | None) -> bool:
    """Whether the loaded dataset has an episode open."""
    dataset = (state or {}).get("dataset")
    return bool(dataset and dataset.get("is_recording"))


def dagger_phase(state: State | None) -> str:
    """``policy``, ``correcting``, ``holding`` or ``other``, as ``daggerPhase`` on the page."""
    control = control_type(state)
    if control == "model":
        return "policy"
    if is_recording(state):
        return "correcting"
    return "holding" if control is None else "other"


def hil_phase(state: State | None) -> str | None:
    """The human-in-the-loop control's phase, or ``None`` when no HiL control runs."""
    control = (state or {}).get("control")
    return control.get("phase") if control and control.get("type") == "hil" else None


def model_control_of(state: State | None) -> dict[str, Any] | None:
    """The model control the session runs now, directly or inside a HiL control."""
    control = (state or {}).get("control")
    if not control:
        return None
    if control.get("type") == "model":
        return dict(control)
    if control.get("type") == "hil" and control.get("model"):
        return dict(control["model"])
    return None


def why_no_dagger(state: State | None, statuses: Statuses) -> str | None:
    """As ``whyNoDagger`` on the page."""
    state = state or {}
    environment = state.get("environment")
    if environment is None:
        return "Load an environment"
    if environment.get("leader_id") is None:
        return "No leader in the environment"
    if state.get("model") is None:
        return "Load a model"
    if state.get("dataset") is None:
        return "Load a dataset"
    for part in ("environment", "model", "dataset"):
        if (failure := failure_of(statuses, part)) is not None:
            return f"{part} failed: {failure}"
    return None


def why_not_recordable(state: State | None, statuses: Statuses) -> str | None:
    """As ``whyNotRecordable`` on the record page."""
    state = state or {}
    if state.get("dataset") is None:
        return "Load a dataset"
    if state.get("environment") is None:
        return "Load an environment"
    if (failure := failure_of(statuses, "environment")) is not None:
        return f"environment failed: {failure}"
    return None


def clock(seconds: float | None) -> str:
    """``m:ss`` of a running episode."""
    if seconds is None:
        return ""
    whole = max(int(seconds), 0)
    return f"{whole // 60}:{whole % 60:02d}"


def _off(label: str, reason: str, icon: str = "") -> Key:
    return Key(label=label, colour=DISABLED, reason=reason, icon=icon)


LONG_PRESS = "long press"
"""The line under a key that acts only when held."""
DRIVING_COMMANDS = frozenset({"set_control", "resume", "take_over"})
"""Commands that can set something driving the follower; one still on its way when HOLD is pressed is undone."""


def _discard(steps: tuple[dict[str, Any], ...]) -> Key:
    return Key("DISCARD", DISCARD, steps, icon="trash", hold_s=DISCARD_HOLD_S, detail=LONG_PRESS, done="Discarded")


def _save(
    label: str,
    steps: tuple[dict[str, Any], ...],
    context: Context,
    *,
    icon: str = "check",
    counts_correction: bool = False,
) -> Key:
    """SAVE, held for a take shorter than :data:`SHORT_TAKE_S` (an unknown length counts as long)."""
    short = context.recording_s is not None and context.recording_s < SHORT_TAKE_S
    return Key(
        label,
        SAVE,
        steps,
        icon=icon,
        counts_correction=counts_correction,
        hold_s=DISCARD_HOLD_S if short else 0.0,
        detail=LONG_PRESS if short else "",
        done="Saved",
    )


def dagger_keys(state: State | None, statuses: Statuses, context: Context) -> list[Key]:
    """GO, SAVE and DISCARD of DAgger: pedals A, B and C of the DAgger page, with its sequences.

    The page's pedal C stops a running model; here HOLD does that, so DISCARD only ever discards.
    """
    phase = dagger_phase(state)
    not_ready = why_no_dagger(state, statuses)
    control = context.model_control
    task = (control or {}).get("task") or context.model_task

    go_label, go_icon = ("RUN MODEL", "robot") if phase == "holding" else ("TAKE OVER", "hand")
    if not_ready is not None:
        go = _off(go_label, not_ready, go_icon)
    elif phase == "correcting":
        go = Key(
            "REC",
            CORRECTING,
            icon="record",
            reason="Recording: save or discard it",
            live=True,
            detail=clock(context.recording_s),
        )
    elif task == "":
        go = _off(go_label, "No task", go_icon)
    elif phase == "holding":
        if control is None:
            go = _off("RUN MODEL", "Run it once in Studio", "robot")
        else:
            go = Key("RUN MODEL", POLICY, ({"command": "set_control", "control": control},), icon="robot")
    else:
        go = Key(
            "TAKE OVER",
            CORRECTING,
            ({"command": "set_control", "control": TELEOP_CONTROL}, {"command": "start_episode", "task": task}),
            icon="hand",
        )

    if not_ready is not None:
        save = _off("ACCEPT", not_ready, "check")
    elif phase != "correcting":
        save = _off("ACCEPT", "Take over first", "check")
    else:
        save = _save("ACCEPT", ({"command": "save_episode"}, HOLD), context, counts_correction=True)

    if phase == "correcting":
        discard = _discard(({"command": "discard_episode"}, HOLD))
    else:
        discard = _off("DISCARD", "Nothing recorded", "trash")
    return [go, save, discard]


def hil_keys(state: State | None, statuses: Statuses, context: Context) -> list[Key]:
    """The human-in-the-loop panel's buttons: GO runs, interrupts or takes over; SAVE keeps a take-over and resumes.

    Plain RESUME (the model goes on without a take-over) is on SETUP, never where SAVE sits.
    """
    phase = hil_phase(state)
    state = state or {}
    no_save = _off("SAVE", "Take over first", "check")
    no_discard = _off("DISCARD", "HiL keeps every take-over", "trash")
    if phase is None:
        can_run = (
            state.get("environment") is not None
            and failure_of(statuses, "environment") is None
            and state.get("model") is not None
            and failure_of(statuses, "model") is None
        )
        if not can_run:
            go = _off("RUN HiL", "Load env + model", "robot")
        elif context.model_control is None:
            go = _off("RUN HiL", "Run it once in Studio", "robot")
        else:
            hil = {
                "type": "hil",
                "model": context.model_control,
                "leader_align_s": 2,
                "takeover_grace_s": 1,
                "phase": "inference",
            }
            go = Key("RUN HiL", POLICY, ({"command": "set_control", "control": hil},), icon="robot")
        return [go, no_save, no_discard]
    if phase == "inference":
        return [Key("INTERRUPT", HOLDING, ({"command": "interrupt"},), icon="stop"), no_save, no_discard]
    if phase == "interrupted":
        return [Key("TAKE OVER", CORRECTING, ({"command": "take_over"},), icon="hand"), no_save, no_discard]
    if phase == "teleop":  # the take-over records
        save = _save("SAVE +\nRESUME", ({"command": "resume"},), context, icon="resume", counts_correction=True)
        return [_off("TAKE OVER", "You drive", "hand"), save, no_discard]
    return [
        _off(label, f"Unknown HiL phase {phase}", icon)
        for label, icon in (("RUN HiL", "robot"), ("SAVE", "check"), ("DISCARD", "trash"))
    ]


def record_keys(state: State | None, statuses: Statuses, context: Context) -> list[Key]:
    """The record page's start, accept and discard; START also switches the leader on."""
    state = state or {}
    recording = is_recording(state)
    environment = state.get("environment") or {}
    autopilot = bool(environment.get("autopilot"))
    not_recordable = why_not_recordable(state, statuses)
    if not_recordable is not None:
        start = _off("START", not_recordable, "record")
    elif autopilot:
        start = _off("START", "Autopilot records", "record")
    elif recording:
        start = Key("REC", CORRECTING, icon="record", reason="Recording", live=True, detail=clock(context.recording_s))
    elif context.dataset_task == "":
        start = _off("START", "No task", "record")
    elif environment.get("leader_id") is None:
        start = _off("START", "No leader to drive", "record")
    else:
        steps: tuple[dict[str, Any], ...] = ({"command": "start_episode", "task": context.dataset_task},)
        if control_type(state) != "teleop":
            steps = ({"command": "set_control", "control": TELEOP_CONTROL}, *steps)
        start = Key("START", CORRECTING, steps, icon="record")
    manual = state.get("dataset") is not None and state.get("environment") is not None and not autopilot
    manual = manual and failure_of(statuses, "environment") is None
    if manual and recording:
        save = _save("SAVE", ({"command": "save_episode"},), context)
        discard = _discard(({"command": "discard_episode"},))
    else:
        reason = "Not recording" if manual else (not_recordable or "Autopilot records")
        save, discard = _off("SAVE", reason, "check"), _off("DISCARD", reason, "trash")
    return [start, save, discard]


def hold_key(state: State | None) -> Key:
    """Hold the follower where it is, whatever drives it (the leader, the model or HiL); the same in every mode.

    It works while another key's commands are on their way too (see the app), and when the state says holding.
    """
    if (state or {}).get("environment") is None:
        return _off("HOLD", "Load an environment", "pause")
    # Always offered: the state may not have caught up with a control that was just sent.
    detail = "ends HiL" if control_type(state) == "hil" else ""
    return Key("HOLD", HOLDING, (HOLD,), icon="pause", detail=detail, done="Holding")


def setup_key(mode: Mode, state: State | None) -> Key:  # noqa: PLR0911 - one answer per case
    """The one extra each mode needs: the leader on in RECORD, RESUME after a HiL interruption."""
    state = state or {}
    control = control_type(state)
    if mode == "record":
        environment = state.get("environment")
        if environment is None:
            return _off("TELEOP\nON", "Load an environment", "headset")
        if control == "teleop":
            return _off("TELEOP\nON", "The leader drives", "headset")
        if environment.get("leader_id") is None:
            return _off("TELEOP\nON", "No leader", "headset")
        return Key("TELEOP\nON", HOLDING, ({"command": "set_control", "control": TELEOP_CONTROL},), icon="headset")
    if mode == "hil":
        if hil_phase(state) == "interrupted":
            return Key("RESUME", POLICY, ({"command": "resume"},), icon="play")
        return _off("RESUME", "Only after an interruption", "play")
    return Key("", DISABLED)


def driver(state: State | None) -> tuple[str, str]:  # noqa: PLR0911 - one answer per driver
    """Who drives the follower, and its colour as the DAgger page's edge."""
    control = control_type(state)
    recording = is_recording(state)
    if state is None:
        return "No session", DISABLED
    if control == "model":
        return "Model drives", POLICY
    if control == "hil":
        phase = hil_phase(state)
        if phase == "inference":
            return "Model drives", POLICY
        if phase == "teleop":
            return "You drive", CORRECTING
        return "Interrupted", HOLDING
    if control == "teleop":
        return "You drive", CORRECTING if recording else HOLDING
    if control == "autopilot":
        return "Autopilot", HOLDING
    return "Holding", CORRECTING if recording else HOLDING


def all_keys(mode: Mode, state: State | None, statuses: Statuses, context: Context) -> list[Key]:
    """The eight keys, in deck order."""
    actions = {"dagger": dagger_keys, "hil": hil_keys, "record": record_keys}[mode](state, statuses, context)
    modes = [Key(MODE_LABELS[name], DISABLED, mode=name, selected=name == mode) for name in MODES]
    return [*actions, hold_key(state), setup_key(mode, state), *modes]


def screen_lines(mode: Mode, state: State | None, context: Context) -> tuple[str, str]:
    """The info screen's two lines: the mode and who drives, then what records."""
    if state is None:
        return ("No Studio session", "Open the run page in Studio")
    dataset = state.get("dataset") or {}
    episodes = dataset.get("episodes_recorded")
    parts = [f"REC {clock(context.recording_s)}".strip() if is_recording(state) else "not recording"]
    if episodes is not None:
        parts.append(f"{episodes} eps")
    if mode in ("dagger", "hil"):
        parts.append(f"{context.corrections} fixes")
    return (f"{MODE_LABELS[mode]} · {driver(state)[0]}", "   ".join(parts))
