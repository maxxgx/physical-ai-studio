"""Real-robot evaluations: scene sets, evaluations and their trials, and results.

A scene set is a project's reusable list of scenes (a spot photo, the objects, the prompt, what counts as
done). An evaluation runs some models on the scenes of one scene set, ``trials_per_scene`` times each, in a
schedule fixed when it is created. Each trial is one episode recorded into the evaluation's dataset while the
model drives, with the prompt as its task; the operator then scores it.

Field names follow the library's ``TaskResult`` where they fit, except that ``success_rate`` is a fraction
(0 to 1) here, as its confidence interval is.
"""

from __future__ import annotations

from typing import Annotated, Literal, get_args
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from schemas.base import BaseIDModel, UTCDatetime
from schemas.model_export import VariantId
from schemas.runtime_session import ExecutionConfig, ModelControlConfig

SceneId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$", description="Stable key of a scene in its set")]
PhotoId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}\.(jpg|png)$", description="A stored scene photo")]


LabelColor = Literal["blue", "orange", "purple", "teal", "red", "green", "yellow", "gray"]
"""A label's colour, from the run screen's palette; the label always shows its name too."""

LABEL_COLORS: tuple[LabelColor, ...] = get_args(LabelColor)

RESERVED_LABEL_KEYS = frozenset({"s", "f"})
"""The run screen scores with S (Success) and F (Fail); Space starts a trial and Esc aborts one."""

TIMEOUT_LABEL = "Timeout"

MAX_LABELS = 32
"""An evaluation's labels, Timeout included."""
"""The label every evaluation has: the time limit ends a trial as Fail with it."""

LabelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


def normal_label_name(name: str) -> str:
    """A label's name as names are compared: trimmed, case aside."""
    return name.strip().casefold()


def _label_key(key: object) -> object:
    """A label's key, lowercase; ``None`` for none."""
    if key is None or key == "":
        return None
    if not isinstance(key, str) or len(key) != 1 or not key.isascii() or not key.isalnum():
        raise ValueError("A label's key is one letter or digit")
    if key.lower() in RESERVED_LABEL_KEYS:
        raise ValueError(f"{key.upper()} scores the trial; pick another key")
    return key.lower()


class LabelWrite(BaseModel):
    """A label for an evaluation, as setup sends it: only the name is required."""

    name: LabelName
    color: LabelColor | None = Field(None, description="Left out, the next colour of the palette")
    key: str | None = Field(
        None, description="A letter or digit that toggles the label on the running trial; not S or F"
    )

    _valid_key = field_validator("key", mode="before")(_label_key)


class LabelUpdate(BaseModel):
    """Rename a label of one evaluation, or change its colour or key; other evaluations keep theirs."""

    name: LabelName | None = None
    color: LabelColor | None = None
    key: str | None = Field(None, description="Null or empty removes the key; left out, it is kept")

    _valid_key = field_validator("key", mode="before")(_label_key)


class EvaluationLabel(BaseModel):
    id: UUID
    name: str
    color: LabelColor
    key: str | None = None
    builtin: Literal["timeout"] | None = None
    """``timeout``: the label the time limit adds; it can be renamed like any other."""


class LabelSuggestion(BaseModel):
    """A label the project's earlier evaluations used, by name (case aside), as the latest of them had it."""

    name: str
    color: LabelColor
    key: str | None = None
    evaluations: int
    """How many of the project's evaluations have a label of this name."""


def _check_labels(labels: list[LabelWrite]) -> list[LabelWrite]:
    names = [normal_label_name(label.name) for label in labels]
    if len(set(names)) != len(names):
        raise ValueError("Label names must be unique within an evaluation")
    keys = [label.key for label in labels if label.key is not None]
    if len(set(keys)) != len(keys):
        raise ValueError("Two labels have the same key")
    return labels


def _new_scene_id() -> str:
    return uuid4().hex[:8]


_Coord = Annotated[float, Field(ge=-100, le=100, allow_inf_nan=False)]


class SimObjectPose(BaseModel):
    """Where a simulation's free object was (``GET /objects`` of the MuJoCo plugin), to put it back there."""

    joint: Annotated[str, Field(min_length=1, max_length=255)]
    position: Annotated[list[_Coord], Field(min_length=3, max_length=3)]
    wxyz: Annotated[list[_Coord], Field(min_length=4, max_length=4)]


class SceneStart(BaseModel):
    """How the scene starts, beyond its photo: the follower's pose and, in a simulation, its objects.

    Taken with the photo from a live session; the follower's pose is also taken when the first trial on a scene
    starts, if the scene has none. A simulated scene is reset to it from the run screen.
    """

    joints: dict[Annotated[str, Field(max_length=255)], Annotated[float, Field(allow_inf_nan=False)]] | None = Field(
        None, description="The follower's measured joint positions, in the robot's own units, by joint name"
    )
    sim_seed: Annotated[int | None, Field(ge=0)] = Field(
        None, description="The simulation's fixed reset seed when the photo was taken"
    )
    sim_objects: Annotated[list[SimObjectPose], Field(max_length=256)] | None = Field(
        None, description="Where the simulation's free objects were when the photo was taken"
    )


class Scene(BaseModel):
    # One schema for reading and writing (clients send scenes back as they read them).
    model_config = ConfigDict(json_schema_mode_override="validation")

    id: SceneId = Field(default_factory=_new_scene_id)
    name: Annotated[str, Field(min_length=1, max_length=255)]
    prompt: Annotated[str, Field(min_length=1, max_length=1000, description="The task the model is given")]
    objects: list[Annotated[str, Field(max_length=255)]] = Field(default_factory=list)
    photo: PhotoId | None = Field(
        None,
        description=(
            "A photo the project stores (from ``POST scene-photos/capture`` or the scene's photo endpoints); "
            "served at /api/projects/{project_id}/scene-photos/{photo}. Left out, a stored scene keeps its own."
        ),
    )
    start: SceneStart | None = Field(None, description="Taken with the photo; left out, a stored scene keeps its own")


class SceneSetWrite(BaseModel):
    """What a client sends to create or replace a scene set.

    A scene's ``photo`` and ``start``, left out, are kept from the stored scene with its id; a ``photo`` sent must be
    one the project stores (a draft photo from ``POST scene-photos/capture``).
    """

    name: Annotated[str, Field(min_length=1, max_length=255)]
    scenes: list[Scene] = Field(default_factory=list)

    @field_validator("scenes", mode="before")
    @classmethod
    def _no_expected(cls, scenes: object) -> object:
        """The prototype's ``expected`` box is gone: refuse it rather than drop it unnoticed."""
        if isinstance(scenes, list) and any(isinstance(scene, dict) and "expected" in scene for scene in scenes):
            raise ValueError("Scenes have no 'expected' any more: put what counts as done in the prompt")
        return scenes

    @field_validator("scenes")
    @classmethod
    def _unique_scene_ids(cls, scenes: list[Scene]) -> list[Scene]:
        ids = [scene.id for scene in scenes]
        if len(set(ids)) != len(ids):
            raise ValueError("Scene ids must be unique within a scene set")
        return scenes


class SceneSet(BaseIDModel):
    project_id: UUID
    name: str
    scenes: list[Scene]
    created_at: UTCDatetime | None = None
    updated_at: UTCDatetime | None = None


class CapturePhoto(BaseModel):
    """Take a scene's photo from a camera of a live runtime session."""

    session_id: str
    camera_key: str = Field(description="The camera's key in the session (``SessionCamera.key``)")


class CapturedPhoto(BaseModel):
    """A photo taken for a scene not saved yet: send ``photo`` and ``start`` with the scene when the set is saved."""

    photo: PhotoId
    start: SceneStart


class SceneReset(BaseModel):
    """Reset a simulated scene for a trial: the follower to the scene's start pose, then its objects."""

    session_id: str = Field(description="The live runtime session whose follower is reset")
    arm: bool = Field(True, description="Move the follower to the scene's start pose")
    objects: bool = Field(True, description="Put the simulation's objects back as the scene's photo shows them")


ObjectsReset = Literal["seed", "poses", "seed_and_poses", "reset", "skipped"]


class SceneResetDone(BaseModel):
    arm: Literal["moved", "skipped"]
    objects: ObjectsReset
    """How the objects were put back: the scene's seed, its object poses, both, or a plain reset of the simulation."""
    moved_s: float = 0.0
    """How long the follower took to reach the start pose."""


class EvaluationModel(BaseModel):
    """A model under evaluation, and how to load it (as ``load_model`` takes it)."""

    model_id: UUID
    backend: str = Field(description="One of the model's ``available_backends``")
    device: str = "auto"
    variant: VariantId = "original"
    name: str = Field("", description="Filled in from the model when the evaluation is created")


class EvaluationControl(BaseModel):
    """How every model is run: a ``ModelControlConfig`` whose task is each trial's prompt."""

    hz: float = Field(30, gt=0, le=500)
    execution: ExecutionConfig = ExecutionConfig()
    grace_s: float = Field(3, ge=0, le=30)

    def for_prompt(self, prompt: str) -> ModelControlConfig:
        return ModelControlConfig(task=prompt, hz=self.hz, execution=self.execution, grace_s=self.grace_s)


ScheduleOrder = Literal["blocked", "abba"]
"""``blocked``: in each scene, all trials of one model, then the next; ``abba``: in each scene, rounds of every
model, the order reversed every other round (A B B A A B ...)."""

AfterTrial = Literal["teleop", "hold"]
"""What drives the follower once a trial ends: the leader arm (if the environment has one), or nothing (hold)."""

EvaluationStatus = Literal["planned", "running", "finished"]

TrialStatus = Literal["pending", "running", "stopped", "scored"]
"""``pending``; ``running`` (the model drives, the episode records); ``stopped`` (the episode was saved or lost,
waiting for its result); ``scored`` (it has a result)."""

TrialEndedBy = Literal["operator", "time_limit", "session_closed", "reset"]

TrialResult = Literal["success", "fail"]
"""What the operator scores a trial. Aborting a trial is not a result: an aborted attempt is not scored."""


class EvaluationCreate(BaseModel):
    # The prototype's ``outcomes`` are gone: refuse them rather than drop them unnoticed.
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1, max_length=255)]
    scene_set_id: UUID
    models: Annotated[list[EvaluationModel], Field(min_length=1, max_length=16)]
    trials_per_scene: Annotated[int, Field(ge=1, le=100, description="Trials of each model on each scene")] = 1
    order: ScheduleOrder = "blocked"
    time_limit_s: Annotated[float | None, Field(gt=0, le=3600)] = 60
    labels: Annotated[list[LabelWrite], Field(max_length=MAX_LABELS)] = Field(
        default_factory=list,
        description=f"The labels trials can carry; {TIMEOUT_LABEL!r} is added if no label has that name",
    )
    control: EvaluationControl = EvaluationControl()
    after_trial: AfterTrial = "teleop"
    environment_id: UUID | None = Field(None, description="If set, a trial starts only with this environment loaded")
    dataset_id: UUID = Field(description="Every trial is recorded into this dataset as one episode")
    operator: Annotated[str, Field(max_length=255)] = ""
    notes: str = ""

    @field_validator("models")
    @classmethod
    def _unique_models(cls, models: list[EvaluationModel]) -> list[EvaluationModel]:
        ids = [model.model_id for model in models]
        if len(set(ids)) != len(ids):
            raise ValueError("A model can be evaluated only once per evaluation")
        return models

    @field_validator("labels")
    @classmethod
    def _valid_labels(cls, labels: list[LabelWrite]) -> list[LabelWrite]:
        return _check_labels(labels)


class EvaluationUpdate(BaseModel):
    name: Annotated[str | None, Field(min_length=1, max_length=255)] = None
    operator: Annotated[str | None, Field(max_length=255)] = None
    notes: str | None = None
    status: Literal["finished"] | None = Field(None, description="End the evaluation early")


class EvaluationTrial(BaseModel):
    index: int
    model_id: UUID
    scene_id: str
    repeat: int
    """Which trial of this model on this scene (0-based)."""
    prompt: str
    status: TrialStatus = "pending"
    result: TrialResult | None = None
    """Set when the trial is scored; an aborted attempt has none."""
    label_ids: list[UUID] = Field(default_factory=list)
    """The evaluation's labels this trial carries, in the evaluation's label order."""
    notes: str = ""
    aborts: int = 0
    """Attempts of this trial that were aborted (not scored) and run again."""
    attempt: int = 0
    """How many times the trial started: labels and results name the attempt they are for."""
    revision: int = 0
    """Goes up with every write of the trial, its labels or note: of two copies, the higher is newer."""
    episode_index: int | None = None
    """The episode in the evaluation's dataset. It shows in the dataset once the session unloads the dataset."""
    ended_by: TrialEndedBy | None = None
    error: str | None = None
    """Why the episode was not saved, when it was not."""
    started_at: UTCDatetime | None = None
    ended_at: UTCDatetime | None = None


class EvaluationSummary(BaseIDModel):
    project_id: UUID
    name: str
    scene_set_id: UUID | None
    scenes: list[Scene]
    """The scenes as they were when the evaluation was created."""
    models: list[EvaluationModel]
    trials_per_scene: int
    order: ScheduleOrder
    time_limit_s: float | None
    labels: list[EvaluationLabel]
    control: EvaluationControl
    after_trial: AfterTrial
    environment_id: UUID | None
    dataset_id: UUID | None
    operator: str
    notes: str
    status: EvaluationStatus
    created_at: UTCDatetime | None = None
    started_at: UTCDatetime | None = None
    finished_at: UTCDatetime | None = None
    n_trials: int = 0
    n_scored: int = 0


class Evaluation(EvaluationSummary):
    trials: list[EvaluationTrial] = Field(default_factory=list)
    current_trial: int | None = Field(None, description="The trial running, or else the first waiting for its score")
    next_trial: int | None = Field(None, description="The first pending trial")

    @model_validator(mode="after")
    def _count(self) -> Evaluation:
        self.n_trials = len(self.trials)
        self.n_scored = sum(trial.status == "scored" for trial in self.trials)
        current = [trial.index for trial in self.trials if trial.status == "running"]
        current += [trial.index for trial in self.trials if trial.status == "stopped"]
        self.current_trial = current[0] if current else None
        self.next_trial = next((trial.index for trial in self.trials if trial.status == "pending"), None)
        return self


class TrialStart(BaseModel):
    session_id: str = Field(description="The live runtime session to run the trial in")


class TrialScore(BaseModel):
    """Score a trial: its result, and (if sent) its labels and note, all in one write."""

    model_config = ConfigDict(extra="forbid")

    result: TrialResult | None = Field(
        description="Success or Fail; null keeps the result of an already scored trial (a note or label change only)"
    )
    attempt: Annotated[
        int, Field(ge=1, description="The attempt scored (``EvaluationTrial.attempt``); refused if another started")
    ]
    label_ids: list[UUID] | None = Field(None, description="Every label the trial carries; left out, kept")
    add_label_ids: list[UUID] = Field(default_factory=list, description="Labels to put on (with no ``label_ids``)")
    remove_label_ids: list[UUID] = Field(default_factory=list, description="Labels to take off (with no ``label_ids``)")
    notes: Annotated[str | None, Field(max_length=5000)] = Field(None, description="Left out, the note is kept")

    @model_validator(mode="after")
    def _one_way_to_set_labels(self) -> TrialScore:
        if self.label_ids is not None and (self.add_label_ids or self.remove_label_ids):
            raise ValueError("Send label_ids, or add_label_ids and remove_label_ids, not both")
        if set(self.add_label_ids) & set(self.remove_label_ids):
            raise ValueError("A label cannot be put on and taken off at once")
        return self


class TrialAttempt(BaseModel):
    """Which attempt an Abort or a retry is for: refused once the trial is scored or another attempt started."""

    model_config = ConfigDict(extra="forbid")

    attempt: Annotated[int, Field(ge=1)]


class TrialAnnotation(BaseModel):
    """Labels on or off, or the note, of one attempt of a trial, without stopping or scoring it.

    Labels go on and off one by one, so a late request never undoes another label (the Timeout the time limit adds).
    """

    model_config = ConfigDict(extra="forbid")

    attempt: Annotated[int, Field(ge=1, description="The attempt the operator labelled; refused once another starts")]
    add_label_ids: list[UUID] = Field(default_factory=list)
    remove_label_ids: list[UUID] = Field(default_factory=list)
    notes: Annotated[str | None, Field(max_length=5000)] = None


class SuccessStats(BaseModel):
    n: int
    """Scored trials."""
    successes: int
    success_rate: float | None
    """``successes / n``, a fraction; ``None`` without scored trials."""
    ci_low: float | None
    ci_high: float | None
    """The Wilson score interval at 95 %."""
    planned: int
    """Trials in the schedule, scored or not."""
    aborted: int = 0
    """Attempts aborted (not scored); never part of ``n``."""
    labels: dict[str, int] = Field(default_factory=dict)
    """Scored trials carrying each label, by label id (a trial counts once per label)."""


class ModelSceneResult(SuccessStats):
    model_id: UUID
    scene_id: str


class ModelResult(SuccessStats):
    model_id: UUID
    name: str


class EvaluationResults(BaseModel):
    evaluation_id: UUID
    cells: list[ModelSceneResult]
    """One per model and scene, in the order of ``models`` then ``scenes``."""
    models: list[ModelResult]
