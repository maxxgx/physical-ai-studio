"""Real-robot evaluations: scene sets, evaluations and their trials, and results.

A scene set is a project's reusable list of scenes (a spot photo, the objects, the prompt, what counts as
done). An evaluation runs some models on the scenes of one scene set, ``trials_per_scene`` times each, in a
schedule fixed when it is created. Each trial is one episode recorded into the evaluation's dataset while the
model drives, with the prompt as its task; the operator then scores it.

Field names follow the library's ``TaskResult`` where they fit, except that ``success_rate`` is a fraction
(0 to 1) here, as its confidence interval is.
"""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.base import BaseIDModel, UTCDatetime
from schemas.model_export import VariantId
from schemas.runtime_session import ExecutionConfig, ModelControlConfig

SceneId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$", description="Stable key of a scene in its set")]
PhotoId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}\.(jpg|png)$", description="A stored scene photo")]


class Outcome(BaseModel):
    """One way a trial can end, as the operator taps it."""

    name: Annotated[str, Field(min_length=1, max_length=64)]
    success: bool = False
    """Whether this outcome counts as a success in the results."""


DEFAULT_OUTCOMES: list[Outcome] = [
    Outcome(name="success", success=True),
    Outcome(name="wrong box"),
    Outcome(name="wrong object"),
    Outcome(name="dropped"),
    Outcome(name="timeout"),
    Outcome(name="human touch"),
]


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
    expected: Annotated[str, Field(max_length=1000, description="What counts as done, e.g. the box")] = ""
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
waiting for the outcome); ``scored``."""

TrialEndedBy = Literal["operator", "time_limit", "session_closed", "reset"]


class EvaluationCreate(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=255)]
    scene_set_id: UUID
    models: Annotated[list[EvaluationModel], Field(min_length=1, max_length=16)]
    trials_per_scene: Annotated[int, Field(ge=1, le=100, description="Trials of each model on each scene")] = 1
    order: ScheduleOrder = "blocked"
    time_limit_s: Annotated[float | None, Field(gt=0, le=3600)] = 60
    outcomes: Annotated[list[Outcome], Field(min_length=1, max_length=32)] = Field(
        default_factory=lambda: [outcome.model_copy() for outcome in DEFAULT_OUTCOMES]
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

    @field_validator("outcomes")
    @classmethod
    def _valid_outcomes(cls, outcomes: list[Outcome]) -> list[Outcome]:
        names = [outcome.name for outcome in outcomes]
        if len(set(names)) != len(names):
            raise ValueError("Outcome names must be unique")
        if not any(outcome.success for outcome in outcomes):
            raise ValueError("At least one outcome must count as a success")
        return outcomes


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
    outcome: str | None = None
    grasp_attempts: int | None = None
    time_to_release_s: float | None = None
    human_touch: bool = False
    notes: str = ""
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
    outcomes: list[Outcome]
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


class TrialOutcome(BaseModel):
    outcome: str = Field(description="One of the evaluation's outcome names")
    grasp_attempts: Annotated[int | None, Field(ge=0, le=1000)] = None
    time_to_release_s: Annotated[float | None, Field(ge=0, le=36000)] = None
    human_touch: bool = False
    notes: str = ""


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
    outcomes: dict[str, int] = Field(default_factory=dict)
    mean_time_to_release_s: float | None = None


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
