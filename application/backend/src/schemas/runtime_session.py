"""Runtime session websocket messages and the session listing.

Client to server: one JSON command per message, each with a ``request_id``
that its ``ack`` echoes. Server to client: ``ack``, ``state`` on change and
``error`` as JSON text, and ``observation`` at the sampling rate as one binary
message per tick: ``[u32 big-endian header length][ObservationMessage JSON][jpeg bytes]``,
the JPEGs concatenated in the order of ``frames``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID  # noqa: TC003 - pydantic resolves annotations at runtime

from pydantic import BaseModel, Field

from schemas.base import UTCDatetime
from schemas.environment import CameraEnvironmentConfiguration, RobotEnvironmentConfiguration
from schemas.model_export import VariantId


class EnvironmentDraft(BaseModel):
    """An environment to load, saved or still being edited in the form."""

    id: UUID | None = None
    """The saved environment this is, if it is one; the session reports it back."""
    name: str = "Unsaved environment"
    robots: list[RobotEnvironmentConfiguration]
    cameras: list[CameraEnvironmentConfiguration] = Field(default_factory=list)


class TeleopControlConfig(BaseModel):
    """Drive the follower from the environment's leader arm."""

    type: Literal["teleop"] = "teleop"
    hz: float = Field(100, gt=0, le=500, description="How often the leader is read; each reading is one command")
    grace_s: float = Field(
        3,
        ge=0,
        le=30,
        description="On every start, the follower closes the gap to the leader over this long instead of jumping",
    )


class ExecutionConfig(BaseModel):
    """How a model's action chunks are requested, as ``physicalai.runtime`` runs them."""

    mode: Literal["sync", "async", "rtc"] = "sync"
    """``sync`` infers in the control's tick and waits; ``async`` infers alongside, while the queue plays;
    ``rtc`` (real-time chunking) infers alongside and guides each new chunk to continue the actions still queued.
    ``rtc`` needs an export made with RTC inputs."""
    request_threshold: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Request the next chunk once this fraction of the current one is left (sync and async)",
    )
    execution_horizon: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description=(
            "RTC: how many of the queued actions the new chunk is guided to continue; at most half the chunk. "
            "Empty: 25, or half the chunk if that is less"
        ),
    )
    max_guidance_weight: float = Field(
        default=5.0, ge=0, le=100, description="RTC: how strongly the new chunk is pulled towards the queued actions"
    )
    initial_latency_s: float | None = Field(
        default=None,
        gt=0,
        le=10,
        description="RTC: seed for the inference delay estimate; empty measures it on the first inferences",
    )


class ModelControlConfig(BaseModel):
    """Drive the follower with the loaded model."""

    type: Literal["model"] = "model"
    task: str = ""
    """What the model is asked to do, for a policy that takes a task."""
    hz: float = Field(30, gt=0, le=500, description="How often an action is taken from the model's queue")
    execution: ExecutionConfig = ExecutionConfig()
    grace_s: float = Field(
        3,
        ge=0,
        le=30,
        description="On every start, the follower closes the gap to the model's actions over this long",
    )


class AutopilotControlConfig(BaseModel):
    """Follow the simulation's demonstrator while autopilot recording runs.

    Only the session starts it, with ``start_autopilot_recording``; ``set_control`` refuses it.
    """

    type: Literal["autopilot"] = "autopilot"
    hz: float = Field(100, gt=0, le=500, description="How often the demonstrator's targets are read")


ControlConfig = Annotated[
    TeleopControlConfig | ModelControlConfig | AutopilotControlConfig, Field(discriminator="type")
]


class LoadEnvironmentCommand(BaseModel):
    command: Literal["load_environment"] = "load_environment"
    request_id: str
    environment: EnvironmentDraft
    unload_incompatible: bool = False
    """Replace a loaded environment even if a loaded part no longer fits it; that part is unloaded.

    Without it such a load fails with ``incompatible_parts`` and changes nothing.
    """


class UnloadEnvironmentCommand(BaseModel):
    command: Literal["unload_environment"] = "unload_environment"
    request_id: str


class ReloadEnvironmentCommand(BaseModel):
    """Connect the loaded environment's devices again, after one failed; the store and dataset stay."""

    command: Literal["reload_environment"] = "reload_environment"
    request_id: str


class ReloadEnvironment(BaseModel):
    """What the session asks the environment, on ``rpc/environment/reload``."""


class LoadModelCommand(BaseModel):
    """Load one of a model's exports to run. Needs an environment whose joints and cameras fit it."""

    command: Literal["load_model"] = "load_model"
    request_id: str
    model_id: UUID
    backend: str
    """One of the model's ``available_backends``."""
    device: str = "auto"
    variant: VariantId = "original"


class UnloadModelCommand(BaseModel):
    command: Literal["unload_model"] = "unload_model"
    request_id: str


class LoadDatasetCommand(BaseModel):
    """Record into this dataset. Needs an environment whose joints and cameras fit it."""

    command: Literal["load_dataset"] = "load_dataset"
    request_id: str
    dataset_id: UUID
    evaluation_id: UUID | None = Field(
        None,
        description=(
            "Required to load an evaluation's recording (``Dataset.kind`` ``evaluation``): only the evaluation that "
            "owns it records into it"
        ),
    )
    fps: int | None = Field(
        None, ge=1, le=100, description="The rate to record a dataset with nothing recorded at; others keep their own"
    )


class UnloadDatasetCommand(BaseModel):
    """Stop recording into the dataset and copy what was recorded back into it."""

    command: Literal["unload_dataset"] = "unload_dataset"
    request_id: str


EXPECTED_DATASET = Field(
    None,
    description=(
        "If set, the command is refused unless this dataset is the one recording. "
        "Automatic recording sets it, since another dataset may be loaded before its command runs"
    ),
)


class StartEpisodeCommand(BaseModel):
    command: Literal["start_episode"] = "start_episode"
    request_id: str
    task: str
    dataset_id: UUID | None = EXPECTED_DATASET
    episode_id: str | None = Field(
        None, max_length=64, description="The client's name for the episode, for ending exactly this one"
    )


EXPECTED_EPISODE = Field(
    None,
    max_length=64,
    description="Refuse unless the open episode is the one started with this ``episode_id``",
)


class SaveEpisodeCommand(BaseModel):
    command: Literal["save_episode"] = "save_episode"
    request_id: str
    dataset_id: UUID | None = EXPECTED_DATASET
    episode_id: str | None = EXPECTED_EPISODE


class DiscardEpisodeCommand(BaseModel):
    command: Literal["discard_episode"] = "discard_episode"
    request_id: str
    dataset_id: UUID | None = EXPECTED_DATASET
    episode_id: str | None = EXPECTED_EPISODE


class AutopilotRecordingOptions(BaseModel):
    """How autopilot recording runs. ``None`` keeps the simulation's default for its scene."""

    max_episodes: Annotated[int, Field(ge=0, le=10_000, description="Stop after this many saved episodes; 0 never")] = 0
    max_attempts: Annotated[int | None, Field(ge=1, le=5, description="The demonstrator's attempts per episode")] = None
    recovery_fraction: Annotated[
        float | None,
        Field(ge=0.0, le=0.5, allow_inf_nan=False, description="Share of episodes that start from a stuck pose"),
    ] = None


class StartAutopilotRecordingCommand(BaseModel):
    """Record the simulation's demonstrator into the loaded dataset until stopped or the budget is used up.

    The session leads the follower with the demonstrator, starts each episode with the episode's
    task, and keeps successes only. Manual episode commands are refused meanwhile.
    """

    command: Literal["start_autopilot_recording"] = "start_autopilot_recording"
    request_id: str
    dataset_id: UUID = Field(..., description="The loaded dataset to record into; refused if another is loaded")
    options: AutopilotRecordingOptions = Field(default_factory=lambda: AutopilotRecordingOptions())  # noqa: PLW0108


class StopAutopilotRecordingCommand(BaseModel):
    """Stop autopilot recording: the follower holds, and an episode being recorded is discarded."""

    command: Literal["stop_autopilot_recording"] = "stop_autopilot_recording"
    request_id: str


class SetControlCommand(BaseModel):
    """Switch what drives the follower. ``null`` holds it where it is."""

    command: Literal["set_control"] = "set_control"
    request_id: str
    control: ControlConfig | None
    within_deg: float | None = Field(default=None, gt=0, le=90)
    """Teleop only, a manual takeover: the jump the operator confirmed. Granted only if, after the switch, the
    leader is still within it of a fresh follower reading (else ``takeover_bound_exceeded``: confirm again)."""
    environment_generation: int | None = None
    """With ``within_deg``: the environment load the operator confirmed it on (``state.environment_generation``);
    another is ``environment_mismatch``."""


class TakeOverWhenAlignedCommand(BaseModel):
    """Hand the held follower to the leader arm once the leader matches it.

    Armed by the ack; teleop engages only after every arm joint is within ``within_deg`` for 300 ms on fresh
    readings, and the arming lapses when the readings go stale. Engaging shows as ``state.control.type == "teleop"``
    with ``state.takeover`` back to null. Refused with ``no_leader``, ``not_comparable``, ``readings_stale`` or
    ``not_held``.
    """

    command: Literal["take_over_when_aligned"] = "take_over_when_aligned"
    request_id: str
    within_deg: float = Field(3, gt=0, le=3, description="At most 3 degrees: the server never engages wider")


class ResumeControlCommand(BaseModel):
    """End a departure: after ``release_and_hold``, no takeover or Start is granted (``session_departing``) until
    this. Send it when the operator is back on the run page and means to drive again."""

    command: Literal["resume_control"] = "resume_control"
    request_id: str


class ReleaseAndHoldCommand(BaseModel):
    """Take the follower from whatever drives it (teleop too), disarm a takeover, and hold it.

    The ack's ``result`` is ``{held_at}``, and only once the robot worker confirms the hold is applied (fresh,
    settled measurements, no gaps); otherwise the ack is ``hold_unconfirmed``. Never waits behind dataset work.
    """

    command: Literal["release_and_hold"] = "release_and_hold"
    request_id: str


class CancelTakeoverCommand(BaseModel):
    """Disarm ``take_over_when_aligned``; the follower stays held."""

    command: Literal["cancel_takeover"] = "cancel_takeover"
    request_id: str


RuntimeSessionCommand = Annotated[
    LoadEnvironmentCommand
    | UnloadEnvironmentCommand
    | ReloadEnvironmentCommand
    | SetControlCommand
    | LoadDatasetCommand
    | UnloadDatasetCommand
    | LoadModelCommand
    | UnloadModelCommand
    | StartEpisodeCommand
    | SaveEpisodeCommand
    | DiscardEpisodeCommand
    | StartAutopilotRecordingCommand
    | StopAutopilotRecordingCommand
    | TakeOverWhenAlignedCommand
    | CancelTakeoverCommand
    | ReleaseAndHoldCommand
    | ResumeControlCommand,
    Field(discriminator="command"),
]


class IncompatiblePart(BaseModel):
    part: Literal["dataset", "model"]
    name: str
    reasons: list[str]


class SessionError(BaseModel):
    message: str
    error_code: str
    parts: list[IncompatiblePart] | None = None
    """With ``incompatible_parts``: what the command would unload, and why."""


class AckMessage(BaseModel):
    type: Literal["ack"] = "ack"
    request_id: str
    ok: bool
    error: SessionError | None = None
    result: dict[str, Any] | None = None


class SessionCamera(BaseModel):
    camera_id: UUID
    name: str
    key: str
    """The store and frame key; also the key a dataset records this camera under."""
    height: int
    width: int


JointUnit = Literal["deg", "rad", "m", "normalized", "unknown"]
"""The unit of a joint's readings, as the robot reports them."""


class SessionJoint(BaseModel):
    """One of the follower's joints, in ``joint_names`` order."""

    name: str
    unit: JointUnit = "unknown"
    role: Literal["arm", "gripper"] = "arm"
    """Only ``arm`` joints gate a takeover; the gripper is listed, never gated."""


class SessionEnvironment(BaseModel):
    environment_id: UUID | None
    """The saved environment, or ``None`` for an unsaved one from the form."""
    name: str
    robot_id: UUID
    leader_id: UUID | None
    autopilot: bool = False
    """Whether the simulation's autopilot leads the follower: it leads only while autopilot recording runs."""
    joint_names: list[str]
    joints: list[SessionJoint] = Field(default_factory=list)
    """The follower's joints with their unit and role, in ``joint_names`` order."""
    cameras: list[SessionCamera]


class SessionDataset(BaseModel):
    dataset_id: UUID
    name: str
    fps: int
    fps_fixed: bool
    """Whether the dataset already has episodes, and so its own rate; a new one takes the rate it is loaded with."""
    is_recording: bool
    episodes_recorded: int
    """Saved in this session and not yet copied into the dataset, which happens when it is unloaded."""


class SessionModel(BaseModel):
    model_id: UUID
    name: str
    backend: str
    device: str
    tasks: list[str] = []
    """The tasks the model takes, when it only knows a fixed set; empty if it takes any text."""
    variant: VariantId = "original"
    resolved_device: str | None = None
    """The device the model worker reports it runs on; never invented: ``None`` when it did not say."""
    rtc: bool = False
    """The loaded export takes RTC inputs, so it can run with ``rtc`` execution."""
    rtc_max_horizon: int | None = None
    """The longest RTC horizon the export's chunk has room for (half of it), when it takes RTC inputs."""


AutopilotRecordingPhase = Literal[
    "starting", "preparing", "recording", "saving", "stopping", "stopped", "done", "failed"
]
"""``starting``; ``preparing`` an episode (the simulation lays out its scene, then every camera must be fresh);
``recording`` it; ``saving`` or discarding it; ``stopping``; then ``done`` (the budget is used up), ``stopped``
(by the user, or by something else the session did) or ``failed``."""

DiscardReason = Literal["failure", "stalled", "aborted", "stale_stream", "too_short", "dataset", "save_failed"]
"""Why an episode was not kept: the demonstrator failed or stalled; the episode was aborted (by a stop, the
simulation, or a leader sample of another episode); a camera went stale; too few frames; the dataset discarded
it (a camera was lost); saving it failed. A success after a retry is kept."""


class AutopilotEpisodeSummary(BaseModel):
    """How the last episode of autopilot recording ended."""

    id: str
    """The simulation's id of the episode."""
    task: str | None = None
    outcome: str | None = None
    """The simulation's outcome: ``success``, ``failure``, ``stalled`` or ``aborted``."""
    clean: bool | None = None
    kept: bool
    reason: str | None = None
    """Why it was discarded, or the simulation's note on a kept one (a regrasp, say)."""
    discard_reason: DiscardReason | None = None
    frames: int | None = None


class AutopilotRecordingState(BaseModel):
    """Autopilot recording in this session: what it does now, and how many episodes it kept and discarded."""

    phase: AutopilotRecordingPhase
    message: str = ""
    scene: str | None = None
    task: str | None = None
    """The task of the episode being prepared or recorded."""
    saved: int = 0
    discarded: int = 0
    discards: dict[DiscardReason, int] = Field(default_factory=dict, description="Discarded episodes by reason")
    max_episodes: int = 0
    last: AutopilotEpisodeSummary | None = None


class TakeoverState(BaseModel):
    """``take_over_when_aligned`` is armed."""

    within_deg: float
    since: UTCDatetime


class SessionState(BaseModel):
    session_id: str
    rerun_url: str | None = None
    """Hosted web viewer for the session's stream; local streams require a browser on the backend host."""
    environment: SessionEnvironment | None = None
    control: ControlConfig | None = None
    """What drives the follower; ``None`` holds it still."""
    dataset: SessionDataset | None = None
    model: SessionModel | None = None
    autopilot_recording: AutopilotRecordingState | None = None
    """The running or last autopilot recording of this session; ``None`` before the first."""
    takeover: TakeoverState | None = None
    """``take_over_when_aligned`` is armed; ``None`` otherwise (and once teleop engaged)."""
    departing: bool = False
    """``release_and_hold`` was asked: no takeover or Start is granted until ``resume_control``."""
    environment_generation: int = 0
    """Which environment load (or reload, in place too) this is; a manual takeover names the one it confirmed."""


class StateMessage(BaseModel):
    type: Literal["state"] = "state"
    data: SessionState


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    component: str
    message: str
    error_code: str
    session_alive: bool
    """False when the session has ended; the socket closes after this message."""


ComponentState = Literal["starting", "running", "failed", "stopped"]


class StatusMessage(BaseModel):
    """A part of the session or one of its devices saying how it is, on ``evt/status/<component>``.

    ``component`` is a path: ``environment``, ``control`` and ``dataset`` are the
    session's parts, ``environment/follower``, ``environment/leader`` and
    ``environment/<camera key>`` the environment's devices. Devices report only
    ``starting``, ``running`` and ``failed``: a part that starts or stops takes its
    devices with it, so their earlier statuses no longer apply.
    """

    type: Literal["status"] = "status"
    component: str
    state: ComponentState
    error: str | None = None
    """Why it failed."""


SessionEvent = Annotated[StateMessage | ErrorMessage, Field(discriminator="type")]
"""What the session publishes on ``evt/session`` for its socket to forward."""


class CommandDone(BaseModel):
    """The reply to a command that has no result."""


class ObservationFrame(BaseModel):
    key: str
    timestamp: float
    size: int
    """Bytes of this JPEG in the message body."""


class AlignmentJoint(BaseModel):
    name: str
    role: Literal["arm", "gripper"]
    delta: float
    """Follower minus leader, in the alignment's unit."""
    move: Literal["+", "-"] | None
    """Which way to move the LEADER to close the gap; ``None`` when within."""
    within: bool


class Alignment(BaseModel):
    """How far the leader is from the held follower, joint by joint, largest gap first."""

    fresh: bool
    """Both readings are at most 0.5 s old."""
    comparable: bool
    """Leader and follower report the same joint names, and every arm joint is in degrees."""
    unit: JointUnit
    max_arm: float | None
    """The largest ``|delta|`` over the arm joints only (the gripper is listed, not gated)."""
    joints: list[AlignmentJoint]
    """Sorted by ``|delta|``, largest first."""


class ObservationMessage(BaseModel):
    """The header of a binary observation message; ``frames`` lists only frames new since the last one.

    Sent at least every 0.5 s even without new data (a heartbeat, with ``frames`` empty).
    """

    type: Literal["observation"] = "observation"
    timestamp: float
    state: dict[str, float] | None
    action: dict[str, float] | None
    frames: list[ObservationFrame]
    state_age_s: float | None = None
    """How old the follower's reading is; ``None`` without one."""
    leader: dict[str, float] | None = None
    """The leader's joints, read while the follower is held (and while teleop runs)."""
    leader_age_s: float | None = None
    alignment: Alignment | None = None
    """Leader against follower; ``None`` without a leader or a follower reading."""


RuntimeSessionServerMessage = Annotated[
    AckMessage | StateMessage | ErrorMessage | StatusMessage | ObservationMessage,
    Field(discriminator="type"),
]


class RuntimeSessionInfo(BaseModel):
    """One live runtime session, for the footer and the robot list."""

    session_id: str
    project_id: UUID
    project_name: str
    started_at: UTCDatetime
    environment_name: str | None
    robot_ids: list[UUID]
    camera_ids: list[UUID]


class RuntimeSessionsMessage(BaseModel):
    """Sent by ``/api/runtime/sessions/ws`` on connect and whenever the list changes."""

    sessions: list[RuntimeSessionInfo]


# Internal bus commands: the evaluation runner sends them; the socket never forwards them.


class ExpectedModel(BaseModel):
    """The exact model a model episode must run with: refused unless the loaded model is this one."""

    model_id: UUID
    backend: str
    variant: VariantId = "original"
    device: str = "auto"


class StartModelEpisodeCommand(BaseModel):
    """Internal (the evaluation runner, never the socket): open a tagged episode and hand the follower to the loaded
    model in one step, under the session lock, with one reply.

    Refused before anything opens if the loaded model is not ``expect``. If either half fails, the episode is
    discarded by its id, the follower held, and the reply is an error naming the half.
    """

    command: Literal["start_model_episode"] = "start_model_episode"
    request_id: str = ""
    dataset_id: UUID
    episode_id: str = Field(max_length=64)
    task: str
    control: ModelControlConfig
    expect: ExpectedModel
    follower_id: UUID | None = None
    """The robot this run drives: refused under the lock unless it is the loaded follower."""
    environment_generation: int | None = None
    """The environment load the runner checked: refused if another was loaded since."""
    deadline: float | None = None
    """``time.monotonic()`` after which nothing may start: the lock wait and both halves count against it."""


class ModelEpisodeStarted(BaseModel):
    """The reply to ``start_model_episode``: the episode records and the model drives, from ``control_acked_at``."""

    start_token: str
    control_acked_at: UTCDatetime
    model: SessionModel


class HoldAndSaveCommand(BaseModel):
    """Internal: take the follower from the model without discarding the open episode, hold it, reply, then save.

    The reply (``HeldReply``) comes once the follower holds; ``evt/episode_saved`` follows when the save is done.
    """

    command: Literal["hold_and_save"] = "hold_and_save"
    request_id: str = ""
    dataset_id: UUID
    episode_id: str = Field(max_length=64)


class GetStateCommand(BaseModel):
    """Ask the session for its state, answered with a ``StateMessage``.

    For a second client on the session's bus (the Stream Deck companion), which joins after the
    browser's socket has already received the state it starts from.
    """

    command: Literal["get_state"] = "get_state"
    request_id: str = ""


class HoldAndDiscardCommand(BaseModel):
    """Internal: as ``hold_and_save``, but the episode is discarded once the follower holds."""

    command: Literal["hold_and_discard"] = "hold_and_discard"
    request_id: str = ""
    dataset_id: UUID
    episode_id: str = Field(max_length=64)


class HoldRequest(BaseModel):
    """Internal: hold the follower, and answer once that is applied.

    Per joint, in ``joint_names`` order: how close to the held target a measurement must be (``near``) and how
    little it may move from the one before (``settle``). Infinite for a joint that is not checked (the gripper).
    """

    near: list[float]
    settle: list[float]
    robot_id: str | None = None
    """The follower to hold: a worker driving another robot refuses (``follower_changed``)."""
    instance: str | None = None
    """The robot worker to hold (its instance id): another worker, a reconnect's say, refuses (``follower_changed``)."""


class HeldReply(BaseModel):
    """The follower holds: nothing drives it."""

    held_at: UTCDatetime


class HoldReceipt(HeldReply):
    """Internal: the robot worker's answer to a hold, bound to its robot and to which of its latches proved it."""

    robot_id: str
    latch: int
    instance: str
    """Which worker answered (a reconnect makes a new one)."""
    releases: int
    """How many releases that worker had taken when it answered: its latch belongs to that release generation."""


class SessionEnded(BaseModel):
    """``POST /api/runtime/sessions/{id}/end``: the session's teardown is confirmed."""

    ended_at: UTCDatetime


class EpisodeEnded(BaseModel):
    """Published on ``evt/episode_ended`` once ``hold_and_save`` or ``hold_and_discard`` has finished the episode."""

    dataset_id: UUID
    episode_id: str
    saved: bool
    """Saved (``hold_and_save``); else discarded, or the save failed (``error``)."""
    error: str | None = None
    episodes_recorded: int | None = None
    """The dataset worker's count after the save: the saved episode is the last of these."""
