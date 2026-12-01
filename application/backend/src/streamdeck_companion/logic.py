"""What each Stream Deck key shows and sends in each state of a runtime session, without the deck or the bus.

The sequences and the readiness checks mirror the Studio pages, so a key does exactly what the
page's button or pedal does: DAgger mode (``dagger-mode.tsx``), the human-in-the-loop inference
panel (``inference-mode.tsx``) and record mode (``record-mode.tsx``). Everything here reads the
session state as the JSON the session publishes, so this module needs neither the bus nor the deck.

Layout of the Stream Deck Neo (two rows of four keys, then two touch keys):

    [ action 1 ] [ action 2 ] [ action 3 ] [ hold / teleop ]
    [  DAGGER  ] [   HiL    ] [  RECORD  ] [ who drives    ]
    (touch: previous mode)                 (touch: next mode)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

POLICY = "#f5c400"
"""The model drives (yellow, dark text), as the DAgger page's edge."""
CORRECTING = "#d92d20"
"""The operator drives and an episode records."""
HOLDING = "#0068b5"
"""The follower holds, or something else drives."""
DISABLED = "#3a3f47"
"""A key that does nothing now; its reason is printed on it."""

TELEOP_CONTROL: dict[str, Any] = {"type": "teleop", "hz": 100, "grace_s": 2}
"""What the robot cell's teleop switch and DAgger's take over send."""
HOLD: dict[str, Any] = {"command": "set_control", "control": None}

Mode = Literal["dagger", "hil", "record"]
MODES: tuple[Mode, ...] = ("dagger", "hil", "record")
MODE_LABELS: dict[Mode, str] = {"dagger": "DAGGER", "hil": "HiL", "record": "RECORD"}

State = Mapping[str, Any]
Statuses = Mapping[str, Mapping[str, Any]]

ACTION_KEYS = (0, 1, 2)
HOLD_KEY = 3
MODE_KEYS = {4: "dagger", 5: "hil", 6: "record"}
STATUS_KEY = 7
TOUCH_PREVIOUS = 8
TOUCH_NEXT = 9


@dataclass(frozen=True)
class Key:
    """One key: what it shows and, when it can act, the commands it sends in order."""

    label: str
    colour: str
    steps: tuple[dict[str, Any], ...] | None = None
    """The commands, sent one after another until one is refused; ``None`` when the key does nothing now."""
    reason: str = ""
    """Why it does nothing now, printed small on the key and shown on the screen when pressed."""
    mode: Mode | None = None
    """A mode key: the mode it switches to."""
    selected: bool = False
    counts_correction: bool = False
    """An accepted DAgger correction, counted on the screen like the page counts it."""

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
    """A key's commands are still being sent."""
    corrections: int = field(default=0)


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


def _off(label: str, reason: str) -> Key:
    return Key(label=label, colour=DISABLED, reason=reason)


def dagger_keys(state: State | None, statuses: Statuses, context: Context) -> list[Key]:  # noqa: PLR0912 - mirrors pedalAction
    """Pedals A, B and C of the DAgger page, with its sequences."""
    phase = dagger_phase(state)
    not_ready = why_no_dagger(state, statuses)
    control = context.model_control
    task = (control or {}).get("task") or context.model_task
    busy = "Still busy"

    if context.busy:
        a = _off("TAKE OVER" if phase != "holding" else "RUN MODEL", busy)
    elif not_ready is not None:
        a = _off("TAKE OVER" if phase != "holding" else "RUN MODEL", not_ready)
    elif phase == "correcting":
        a = _off("TAKE OVER", "Accept or discard first")
    elif task == "":
        a = _off("TAKE OVER", "No task")
    elif phase == "holding":
        if control is None:
            a = _off("RUN MODEL", "Run it once in Studio")
        else:
            a = Key("RUN MODEL", POLICY, ({"command": "set_control", "control": control},))
    else:
        a = Key(
            "TAKE OVER",
            CORRECTING,
            ({"command": "set_control", "control": TELEOP_CONTROL}, {"command": "start_episode", "task": task}),
        )

    if context.busy:
        b = _off("ACCEPT", busy)
    elif not_ready is not None:
        b = _off("ACCEPT", not_ready)
    elif phase != "correcting":
        b = _off("ACCEPT", "Take over first")
    else:
        b = Key("ACCEPT", HOLDING, ({"command": "save_episode"}, HOLD), counts_correction=True)

    if context.busy:
        c = _off("DISCARD", busy)
    elif phase == "correcting":
        c = Key("DISCARD", HOLDING, ({"command": "discard_episode"}, HOLD))
    elif phase == "policy":
        c = Key("STOP", HOLDING, (HOLD,))
    else:
        c = _off("DISCARD", "Nothing to discard")
    return [a, b, c]


def hil_keys(state: State | None, statuses: Statuses, context: Context) -> list[Key]:
    """The human-in-the-loop panel's play and phase buttons."""
    phase = hil_phase(state)
    state = state or {}
    if context.busy:
        return [_off(label, "Still busy") for label in ("INTERRUPT", "TAKE OVER", "RESUME")]
    if phase is None:
        can_run = (
            state.get("environment") is not None
            and failure_of(statuses, "environment") is None
            and state.get("model") is not None
            and failure_of(statuses, "model") is None
        )
        if not can_run:
            start = _off("RUN HiL", "Load env + model")
        elif context.model_control is None:
            start = _off("RUN HiL", "Run it once in Studio")
        else:
            hil = {
                "type": "hil",
                "model": context.model_control,
                "leader_align_s": 2,
                "takeover_grace_s": 1,
                "phase": "inference",
            }
            start = Key("RUN HiL", POLICY, ({"command": "set_control", "control": hil},))
        return [start, _off("TAKE OVER", "Start HiL first"), _off("RESUME", "Start HiL first")]
    if phase == "inference":
        return [
            Key("INTERRUPT", HOLDING, ({"command": "interrupt"},)),
            _off("TAKE OVER", "Interrupt first"),
            _off("RESUME", "Model runs"),
        ]
    if phase == "interrupted":
        return [
            _off("INTERRUPT", "Interrupted"),
            Key("TAKE OVER", CORRECTING, ({"command": "take_over"},)),
            Key("RESUME", POLICY, ({"command": "resume"},)),
        ]
    return [  # teleop: the episode records
        _off("INTERRUPT", "You drive"),
        _off("TAKE OVER", "You drive"),
        Key("SAVE +\nRESUME", POLICY, ({"command": "resume"},), counts_correction=True),
    ]


def record_keys(state: State | None, statuses: Statuses, context: Context) -> list[Key]:
    """The record page's start, accept and discard."""
    state = state or {}
    recording = is_recording(state)
    autopilot = bool((state.get("environment") or {}).get("autopilot"))
    not_recordable = why_not_recordable(state, statuses)
    if context.busy:
        return [_off(label, "Still busy") for label in ("START", "ACCEPT", "DISCARD")]
    if not_recordable is not None:
        start = _off("START", not_recordable)
    elif autopilot:
        start = _off("START", "Autopilot records")
    elif recording:
        start = _off("START", "Recording")
    elif context.dataset_task == "":
        start = _off("START", "No task")
    else:
        start = Key("START", CORRECTING, ({"command": "start_episode", "task": context.dataset_task},))
    manual = state.get("dataset") is not None and state.get("environment") is not None and not autopilot
    manual = manual and failure_of(statuses, "environment") is None
    if manual and recording:
        accept = Key("ACCEPT", HOLDING, ({"command": "save_episode"},))
        discard = Key("DISCARD", HOLDING, ({"command": "discard_episode"},))
    else:
        reason = "Not recording" if manual else (not_recordable or "Autopilot records")
        accept, discard = _off("ACCEPT", reason), _off("DISCARD", reason)
    return [start, accept, discard]


def hold_key(mode: Mode, state: State | None, context: Context) -> Key:  # noqa: PLR0911
    """Hold the follower where it is; on the record page, switch teleoperation on and off instead."""
    state = state or {}
    control = control_type(state)
    if context.busy:
        return _off("HOLD", "Still busy")
    if mode == "record":
        environment = state.get("environment")
        if environment is None:
            return _off("TELEOP", "Load an environment")
        if control == "teleop":
            return Key("TELEOP\nOFF", HOLDING, (HOLD,))
        if environment.get("leader_id") is None:
            return _off("TELEOP", "No leader")
        return Key("TELEOP\nON", CORRECTING, ({"command": "set_control", "control": TELEOP_CONTROL},))
    if control is None:
        return _off("HOLD", "Holding")
    return Key("HOLD", HOLDING, (HOLD,))


def status_key(state: State | None) -> Key:  # noqa: PLR0911 - one label per driver
    """Who drives the follower, in the colours of the DAgger page's edge."""
    control = control_type(state)
    recording = is_recording(state)
    if state is None:
        return _off("NO\nSESSION", "Open Studio")
    if control == "model":
        return Key("MODEL\nDRIVES", POLICY)
    if control == "hil":
        phase = hil_phase(state)
        if phase == "inference":
            return Key("MODEL\nDRIVES", POLICY)
        if phase == "teleop":
            return Key("YOU\nDRIVE ●", CORRECTING)
        return Key("HOLD", HOLDING)
    if control == "teleop":
        return Key("YOU\nDRIVE ●" if recording else "YOU\nDRIVE", CORRECTING if recording else HOLDING)
    if control == "autopilot":
        return Key("AUTO\nPILOT", HOLDING)
    return Key("HOLD ●" if recording else "HOLD", CORRECTING if recording else HOLDING)


def all_keys(mode: Mode, state: State | None, statuses: Statuses, context: Context) -> list[Key]:
    """The eight keys, in deck order."""
    actions = {"dagger": dagger_keys, "hil": hil_keys, "record": record_keys}[mode](state, statuses, context)
    modes = [
        Key(MODE_LABELS[name], "#ffffff" if name == mode else "#1f2328", mode=name, selected=name == mode)
        for name in MODES
    ]
    return [*actions, hold_key(mode, state, context), *modes, status_key(state)]


def screen_lines(mode: Mode, state: State | None, context: Context) -> tuple[str, str]:
    """The info screen's two lines: who drives and what records."""
    if state is None:
        return ("No Studio session", "Open the run page in Studio")
    status = status_key(state).label.replace("\n", " ")
    dataset = state.get("dataset") or {}
    episodes = dataset.get("episodes_recorded")
    recording = "REC ●" if is_recording(state) else "not recording"
    second = f"{recording} · {episodes} eps" if episodes is not None else recording
    if mode in ("dagger", "hil"):
        second += f" · {context.corrections} fixes"
    return (f"{MODE_LABELS[mode]} · {status}", second)
