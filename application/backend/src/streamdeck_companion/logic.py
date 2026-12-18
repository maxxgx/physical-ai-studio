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

SETUP is the one extra each mode needs: the leader on in RECORD; in HiL, the model back on after an
interruption, or, while nothing runs (after HOLD), TELEOP RESET: the leader drives, nothing records, to
reset the scene before RUN HiL starts the next rollout. The screen says who drives and what
records; the touch keys light in the driver's colour.

A fourth mode, ARMS, has no tab: the touch keys reach it. It moves the follower home and releases an
arm for posing by hand (an arm stuck in an awkward pose):

    [ HOME ] [ RELEASE LEFT ] [ RELEASE RIGHT ] [ HOLD ]   HOME runs only while held (after 1 s);
    [      ] [    DAGGER    ] [      HiL      ] [RECORD]   RELEASE takes a 2 s long press, and turns
                                                           into HOLD LEFT HERE (1 s) once released
While an arm is released or the follower moves home, every mode's screen says so, and the other modes'
keys do nothing.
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

Mode = Literal["eval", "dagger", "hil", "record", "arms"]
MODES: tuple[Mode, ...] = ("eval", "dagger", "hil", "record", "arms")
"""In the order the touch keys go through them."""
TAB_MODES: tuple[Mode, ...] = ("dagger", "hil", "record")
"""The modes with a key of their own; ARMS and EVAL are reached via touch keys / dials / auto-switch."""
MODE_LABELS: dict[Mode, str] = {
    "eval": "EVAL",
    "dagger": "DAGGER",
    "hil": "HiL",
    "record": "RECORD",
    "arms": "ARMS",
}
RELEASE_HOLD_S = 2.0
"""How long RELEASE LEFT / RIGHT must be held: the arm then sinks unless supported."""
HOLD_HERE_S = 1.0
"""How long HOLD LEFT / RIGHT HERE must be held."""
HOME_ARM_S = 1.0
"""How long HOME is held before the arms start moving; they keep moving only while it stays held."""
HOME_REPEAT_S = 0.2
"""How often a held HOME asks the session again; the session stops the move after ``HOME_LEASE_S`` without."""
HOME_LEASE_S = 0.6
HOME_SPEED = 15.0
"""Fastest joint speed of a move home, degrees per second."""
OPENARM_HOME_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_yaw",
    "wrist_pitch",
    "wrist_roll",
)
OPENARM_HOME: dict[str, float] = {
    "left_shoulder_pitch": 42.3,
    "left_shoulder_roll": -2.9,
    "left_shoulder_yaw": -0.3,
    "left_elbow": 111.7,
    "left_wrist_yaw": -1.9,
    "left_wrist_pitch": 27.9,
    "left_wrist_roll": -12.1,
    "right_shoulder_pitch": -38.5,
    "right_shoulder_roll": 0.3,
    "right_shoulder_yaw": 9.1,
    "right_elbow": 110.3,
    "right_wrist_yaw": 8.8,
    "right_wrist_pitch": -17.6,
    "right_wrist_roll": 27.0,
}
"""The bimanual OpenArm's home, degrees: the median first frame of the 88 episodes of Studio dataset
vial-handling-v3 (elbows bent ~110 deg, forearms forward over the table). Grippers never move. To be
checked once with the robot (CES2027.md); ``home`` in streamdeck.json replaces it."""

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
    pressing: str = ""
    """What the screen says while the key is held to confirm (``SUPPORT THE LEFT ARM``)."""
    repeat: tuple[dict[str, Any], ...] | None = None
    """Hold to run: once the hold is confirmed and ``steps`` went through, sent every ``HOME_REPEAT_S`` while
    the key stays down; letting go sends HOLD."""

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
    home: dict[str, float] = field(default_factory=lambda: dict(OPENARM_HOME))
    """Joint positions of home, by joint name without ``.pos``."""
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
        phase = hil_phase(state)
        if phase == "interrupted":
            return Key("RESUME", POLICY, ({"command": "resume"},), icon="play")
        if phase is not None:
            return _off("RESUME", "Only after an interruption", "play")
        # Nothing runs (HOLD ended the rollout): drive with the leader, recording nothing, to reset the scene.
        environment = state.get("environment")
        if environment is None:
            return _off("TELEOP\nRESET", "Load an environment", "headset")
        if control == "teleop":
            return _off("TELEOP\nRESET", "The leader drives", "headset")
        if environment.get("leader_id") is None:
            return _off("TELEOP\nRESET", "No leader", "headset")
        return Key("TELEOP\nRESET", HOLDING, ({"command": "set_control", "control": TELEOP_CONTROL},), icon="headset")
    return Key("", DISABLED)


def driver(state: State | None) -> tuple[str, str]:  # noqa: PLR0911 - one answer per driver
    """Who drives the follower, and its colour as the DAgger page's edge; a released arm or a move home first."""
    control = control_type(state)
    recording = is_recording(state)
    if state is None:
        return "No session", DISABLED
    if released := released_sides(state):
        if "unknown" in released:
            return "Arms unknown: support", DISCARD
        sides = "Both arms" if "all" in released or len(released) > 1 else f"{released[0].capitalize()} arm"
        return f"{sides} released", DISCARD
    if homing(state):
        return "Moving home", HOLDING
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


def follower_of(state: State | None) -> dict[str, Any]:
    """The session's follower state: released arms and a move home."""
    return dict((state or {}).get("follower") or {})


def released_sides(state: State | None) -> list[str]:
    """The follower's arms released for posing by hand (``left``, ``right``, or ``all``)."""
    return list(follower_of(state).get("released") or [])


def homing(state: State | None) -> bool:
    """Whether the follower moves home."""
    return bool(follower_of(state).get("homing"))


def _joints(state: State | None) -> list[str]:
    """The follower's joint names without ``.pos``."""
    names = ((state or {}).get("environment") or {}).get("joint_names") or []
    return [str(name).removesuffix(".pos") for name in names]


def _why_arms_busy(state: State | None) -> str | None:
    """Why the arms cannot be released or moved home now (as the session checks), else ``None``."""
    state = state or {}
    if state.get("environment") is None:
        return "Load an environment"
    if control_type(state) is not None:
        return "Something drives: HOLD first"
    if is_recording(state):
        return "An episode records"
    if (state.get("autopilot_recording") or {}).get("phase") not in (None, "stopped", "done", "failed"):
        return "Automatic recording runs"
    return None


def arms_keys(state: State | None, context: Context) -> list[Key]:
    """HOME (hold to run) and each arm's RELEASE / HOLD HERE."""
    joints = _joints(state)
    released = released_sides(state)
    busy = _why_arms_busy(state)
    positions = {name: value for name, value in context.home.items() if name in joints}
    if homing(state):
        home = Key("MOVING\nHOME", HOLDING, icon="home", reason="Let go to stop", live=True)
    elif busy is not None:
        home = _off("HOME", busy, "home")
    elif released:
        home = _off("HOME", "Hold the released arm first", "home")
    elif not positions or len(positions) != len([name for name in joints if "gripper" not in name]):
        home = _off("HOME", "No home for this robot", "home")
    else:
        start = {"command": "move_follower_home", "positions": positions, "speed": HOME_SPEED, "lease_s": HOME_LEASE_S}
        home = Key(
            "HOME",
            HOLDING,
            (start,),
            icon="home",
            hold_s=HOME_ARM_S,
            detail="hold to run",
            pressing="Keep holding: the arms move home while held",
            repeat=({**start, "renew": True},),
        )
    sides = [side for side in ("left", "right") if any(name.startswith(f"{side}_") for name in joints)]
    keys = []
    for side in ("left", "right"):
        label = side.upper()
        if side not in sides:
            keys.append(_off(f"RELEASE\n{label}", "No such arm", "hand"))
        elif side in released or "all" in released or "unknown" in released:
            keys.append(
                Key(
                    f"HOLD {label}\nHERE",
                    HOLDING,
                    ({"command": "release_follower", "released": False, "side": side},),
                    icon="pause",
                    hold_s=HOLD_HERE_S,
                    detail="long press",
                    pressing=f"Hold the {side} arm still: it stiffens where it is",
                    done=f"{side.capitalize()} arm held",
                )
            )
        elif busy is not None or homing(state):
            keys.append(_off(f"RELEASE\n{label}", busy or "Moving home", "hand"))
        else:
            keys.append(
                Key(
                    f"RELEASE\n{label}",
                    DISCARD,
                    ({"command": "release_follower", "released": True, "side": side},),
                    icon="hand",
                    hold_s=RELEASE_HOLD_S,
                    detail="support it",
                    pressing=f"SUPPORT THE {label} ARM",
                    done=f"{side.capitalize()} arm released: support it",
                )
            )
    return [home, *keys]


def all_keys(mode: Mode, state: State | None, statuses: Statuses, context: Context) -> list[Key]:
    """The eight keys, in deck order. While an arm is released, only ARMS and HOLD act."""
    if mode == "arms":
        actions = arms_keys(state, context)
        setup = Key("", DISABLED)
    else:
        actions = {"dagger": dagger_keys, "hil": hil_keys, "record": record_keys}[mode](state, statuses, context)
        setup = setup_key(mode, state)
        if released_sides(state):
            reason = "An arm is released (ARMS)"
            actions = [_off(key.label, reason, key.icon) for key in actions]
            setup = _off(setup.label, reason, setup.icon) if setup.label else setup
    modes = [Key(MODE_LABELS[name], DISABLED, mode=name, selected=name == mode) for name in TAB_MODES]
    return [*actions, hold_key(state), setup, *modes]


def screen_lines(mode: Mode, state: State | None, context: Context) -> tuple[str, str]:
    """The info screen's two lines: the mode and who drives, then what records."""
    if state is None:
        return ("No Studio session", "Open the run page in Studio")
    if released_sides(state):
        return (f"{MODE_LABELS[mode]} · {driver(state)[0]}", "SUPPORT IT · gripper still holds")
    if homing(state):
        return (f"{MODE_LABELS[mode]} · {driver(state)[0]}", "Keep HOME held · let go to stop")
    dataset = state.get("dataset") or {}
    episodes = dataset.get("episodes_recorded")
    parts = [f"REC {clock(context.recording_s)}".strip() if is_recording(state) else "not recording"]
    if episodes is not None:
        parts.append(f"{episodes} eps")
    if mode in ("dagger", "hil"):
        parts.append(f"{context.corrections} fixes")
    return (f"{MODE_LABELS[mode]} · {driver(state)[0]}", "   ".join(parts))
