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
from schemas.runtime_session import ExecutionConfig, JointUnit, ModelControlConfig, SessionModel

SceneId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$", description="Stable key of a scene in its set")]
PhotoId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}\.(jpg|png)$", description="A stored scene photo")]
CameraKey = Annotated[str, Field(min_length=1, max_length=255, description="A session camera's key")]


LabelColor = Literal["blue", "orange", "purple", "teal", "red", "green", "yellow", "gray"]
"""A label's colour, from the run screen's palette; the label always shows its name too."""

LABEL_COLORS: tuple[LabelColor, ...] = get_args(LabelColor)

RESERVED_LABEL_KEYS = frozenset({"s", "f", "e", "n", "r", "c"})
"""The run screen's own keys: S (Success), F (Fail), E (Edit), N (Note), R (scene matches photo), C (Compare);
Space starts a trial and Esc aborts one."""

TIMEOUT_LABEL = "Timeout"
"""The label every evaluation has: the time limit ends a trial as Fail with it."""

MAX_LABELS = 32
"""An evaluation's labels, Timeout included."""

MAX_MODELS = 4
"""Models in one evaluation; their order is their slot (colour)."""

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
        raise ValueError(f"{key.upper()} is a run screen key; pick another key")
    return key.lower()


class LabelWrite(BaseModel):
    """A label for an evaluation, as setup sends it: only the name is required."""

    name: LabelName
    color: LabelColor | None = Field(None, description="Left out, the next colour of the palette")
    key: str | None = Field(
        None, description="A letter or digit that toggles the label on the running trial; not S, F, E, N, R or C"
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
    name: Annotated[str, Field(max_length=255)] = Field(
        "", description="Empty, the server names it ``Scene N`` (its position when first saved; stable after)"
    )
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
    photo_camera: Annotated[str, Field(min_length=1, max_length=255)] | None = Field(
        None,
        description=(
            "The session camera (``SessionCamera.key``) the photo was taken with, so the run screen shows that camera "
            "and lines it up with the photo; ``None`` for an uploaded photo or one taken before cameras were kept. "
            "It goes with ``photo``: sent with a photo it is that photo's, left out with the photo a stored scene "
            "keeps its own."
        ),
    )
    camera_photos: Annotated[dict[CameraKey, PhotoId], Field(max_length=16)] | None = Field(
        None,
        description=(
            "Every camera's frame taken with the photo, by session camera key (``photo_camera``'s frame is "
            "``photo``): the run screen lines each live camera up with its own. ``None`` for an uploaded photo or "
            "one taken before. It goes with ``photo`` as ``photo_camera`` does."
        ),
    )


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
    """Take a scene's photo from a camera of a live runtime session, or only its start pose.

    Every capture or upload stores a new photo; a stored photo is never overwritten.
    """

    session_id: str
    camera_key: str = Field(description="The camera's key in the session (``SessionCamera.key``)")
    photo: bool = Field(True, description="False takes only the start pose (Replace with current pose)")


class CapturedPhoto(BaseModel):
    """A photo taken for a scene not saved yet: send ``photo`` and ``start`` with the scene when the set is saved."""

    photo: PhotoId | None
    """``None`` when only the pose was taken."""
    start: SceneStart
    camera_key: str | None = None
    """The camera the photo was taken with (send it as the scene's ``photo_camera``); ``None`` with no photo."""
    camera_photos: dict[str, PhotoId] = Field(default_factory=dict)
    """Every camera's frame taken with it, by camera key (send it as the scene's ``camera_photos``); empty with no
    photo."""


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
    color: LabelColor | None = Field(
        None,
        description="Optional custom colour for this model slot; None uses the default slot palette",
    )
    execution: ExecutionConfig | None = Field(
        None,
        description="Per-model execution override; None uses the evaluation's shared ``control.execution``",
    )


def model_entry_key(model: EvaluationModel, default_execution: ExecutionConfig) -> tuple[object, ...]:
    """Identity key for one model entry: the same model may appear more than once if its execution/export differs."""
    eff = model.execution or default_execution
    return (
        model.model_id,
        model.backend,
        model.variant,
        model.device,
        eff.mode,
        eff.request_threshold,
        eff.execution_horizon,
        eff.max_guidance_weight,
        eff.initial_latency_s,
    )


def trial_matches_slot(trial: EvaluationTrial, slot: int, model: EvaluationModel) -> bool:
    """Whether ``trial`` belongs to ``models[slot]`` (using ``model_slot`` when set, else legacy ``model_id``)."""
    if trial.model_slot is not None:
        return trial.model_slot == slot
    return trial.model_id == model.model_id


def trial_model_entry(models: list[EvaluationModel], trial: EvaluationTrial) -> EvaluationModel:
    """Resolve the ``EvaluationModel`` entry for ``trial`` (by ``model_slot`` when set, else ``model_id``)."""
    if trial.model_slot is not None and 0 <= trial.model_slot < len(models):
        return models[trial.model_slot]
    return next(m for m in models if m.model_id == trial.model_id)


class EvaluationControl(BaseModel):
    """How every model is run: a ``ModelControlConfig`` whose task is each trial's prompt."""

    hz: float = Field(30, gt=0, le=500)
    execution: ExecutionConfig = ExecutionConfig()
    grace_s: float = Field(3, ge=0, le=30)

    def for_prompt(self, prompt: str, execution: ExecutionConfig | None = None) -> ModelControlConfig:
        return ModelControlConfig(
            task=prompt,
            hz=self.hz,
            execution=execution if execution is not None else self.execution,
            grace_s=self.grace_s,
        )


ScheduleOrder = Literal["blocked", "same", "abba"]
"""``blocked`` (Reverse order each scene): in each scene, all trials of one model, then the next, the model order
reversed every other scene; ``same``: as ``blocked`` with the same model order in every scene; ``abba`` (Alternate
within a scene): in each scene, rounds of every model, the order reversed every other round (A B B A A B ...)."""

AfterTrial = Literal["teleop", "hold"]
"""What drives the follower once a trial ends: the leader arm (if the environment has one), or nothing (hold)."""

EvaluationStatus = Literal["planned", "running", "finished"]

TrialStatus = Literal["pending", "running", "stopped", "scored", "skipped"]
"""``pending``; ``running`` (the model drives, the episode records); ``stopped`` (the episode was saved or lost,
waiting for its result); ``scored`` (it has a result); ``skipped`` (its model was skipped; it never runs)."""

TrialEndedBy = Literal["operator", "time_limit", "session_closed", "recording_lost", "reset"]
"""``session_closed`` and ``recording_lost`` (the recorder lost the episode while the model drove) interrupt an
attempt: it is not scored, and Prepare retry runs it again."""

INTERRUPTED_BY = frozenset({"session_closed", "recording_lost"})
"""How an attempt ends interrupted: not scored, run again by Prepare retry."""

TrialResult = Literal["success", "fail"]
"""What the operator scores a trial. Aborting a trial is not a result: an aborted attempt is not scored."""

MAX_MULTI_EVAL_ITEMS = 100
"""Maximum target or logged items per trial in multi-eval mode."""


class MultiEvalConfig(BaseModel):
    """Configuration for multi-eval mode where each trial evaluates multiple repeated items/units.

    When ``target_count`` is set (e.g. 5 objects on a table), a trial auto-finishes once ``target_count`` items are
    logged; finishing early or timing out pads remaining items as ``fail``. When ``target_count`` is ``None``
    (open-ended, e.g. continuous conveyor sorting), items are tallied until the operator finishes or time runs out.
    Optional ``scene_counts`` override the target count for specific scene IDs.
    """

    target_count: Annotated[
        int | None,
        Field(ge=1, le=MAX_MULTI_EVAL_ITEMS, description="Target items per trial; null = open-ended counter"),
    ] = 5
    scene_counts: dict[SceneId, Annotated[int, Field(ge=1, le=MAX_MULTI_EVAL_ITEMS)]] = Field(
        default_factory=dict,
        description="Optional per-scene target count overrides keyed by scene id",
    )


def trial_target_count(multi_eval: MultiEvalConfig | None, scene_id: str) -> int | None:
    """Target item count for one trial's scene, or ``None`` for standard / open-ended multi-eval."""
    if multi_eval is None:
        return None
    if scene_id in multi_eval.scene_counts:
        return multi_eval.scene_counts[scene_id]
    return multi_eval.target_count


def normalize_item_outcomes(
    outcomes: list[TrialResult] | None,
    *,
    target_count: int | None,
    pad_missing_as_fail: bool = False,
) -> list[TrialResult]:
    """Validate/clamp item outcomes for a multi-eval trial and optionally pad unlogged items as fail on finalize."""
    items = list(outcomes or [])
    if target_count is not None:
        items = items[:target_count]
        if pad_missing_as_fail and len(items) < target_count:
            items.extend(["fail"] * (target_count - len(items)))
    return items


def derive_multi_eval_result(outcomes: list[TrialResult], target_count: int | None) -> TrialResult:
    """Overall pass/fail for a multi-eval trial: ``success`` iff all target (or logged, >=1) items succeeded."""
    if target_count is not None:
        all_ok = len(outcomes) >= target_count and all(o == "success" for o in outcomes[:target_count])
        return "success" if all_ok else "fail"
    return "success" if len(outcomes) > 0 and all(o == "success" for o in outcomes) else "fail"


class EvaluationCreate(BaseModel):
    # The prototype's ``outcomes`` are gone: refuse them rather than drop them unnoticed.
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1, max_length=255)]
    scene_set_id: UUID
    models: Annotated[list[EvaluationModel], Field(min_length=1, max_length=MAX_MODELS)]
    trials_per_scene: Annotated[int, Field(ge=1, le=100, description="Trials of each model on each scene")] = 1
    order: ScheduleOrder = "blocked"
    time_limit_s: Annotated[float | None, Field(gt=0, le=3600)] = 60
    labels: Annotated[list[LabelWrite], Field(max_length=MAX_LABELS)] = Field(
        default_factory=list,
        description=f"The labels trials can carry; {TIMEOUT_LABEL!r} is added if no label has that name",
    )
    control: EvaluationControl = EvaluationControl()
    multi_eval: MultiEvalConfig | None = Field(
        None, description="Enable multi-eval (multiple pass/fail items per trial); null = standard single pass/fail"
    )
    after_trial: AfterTrial = "teleop"
    environment_id: UUID | None = Field(None, description="If set, a trial starts only with this environment loaded")
    dataset_id: UUID = Field(description="Every trial is recorded into this dataset as one episode")
    operator: Annotated[str, Field(max_length=255)] = ""
    notes: str = ""

    @model_validator(mode="after")
    def _unique_models(self) -> EvaluationCreate:
        keys = [model_entry_key(model, self.control.execution) for model in self.models]
        if len(set(keys)) != len(keys):
            raise ValueError(
                "Duplicate model with the same format and execution settings; pick a different execution mode"
            )
        return self

    @field_validator("labels")
    @classmethod
    def _valid_labels(cls, labels: list[LabelWrite]) -> list[LabelWrite]:
        return _check_labels(labels)


class EvaluationUpdate(BaseModel):
    name: Annotated[str | None, Field(min_length=1, max_length=255)] = None
    operator: Annotated[str | None, Field(max_length=255)] = None
    notes: str | None = None
    status: Literal["finished"] | None = Field(None, description="End the evaluation early")


class PoseOffset(BaseModel):
    """How far the follower was from the scene's start pose when the trial started, arm joints only."""

    unit: JointUnit
    max: float
    """The largest ``|offset|`` over the arm joints."""
    worst: str
    """The joint with the largest offset."""
    joints: dict[str, float]
    """Follower minus start pose, by arm joint name."""


class TrialRuntime(BaseModel):
    """How the model ran, as the session acknowledged it at Start."""

    backend: str
    variant: VariantId
    device_requested: str
    device_resolved: str | None = None
    """What the model worker reported; ``None`` when it did not say."""


class EvaluationTrial(BaseModel):
    index: int
    model_id: UUID
    model_slot: int | None = Field(
        None,
        description="Index into Evaluation.models (0..3) so the same model can run with different executions",
    )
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
    vibe_score: Annotated[int | None, Field(ge=1, le=5)] = None
    """Optional 1-5 subjective quality ('vibe') rating."""
    item_outcomes: list[TrialResult] | None = None
    """Ordered per-item outcomes (``success`` / ``fail``) in multi-eval mode; ``None`` for standard evaluations."""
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
    """When the session acknowledged the start (episode open and model in control): the clock starts here."""
    ended_at: UTCDatetime | None = None
    start_pose_offset: PoseOffset | None = None
    """Measured by the server at Start; ``None``: not measured (no start pose, or no fresh reading)."""
    runtime: TrialRuntime | None = None
    held_at: UTCDatetime | None = None
    """When the follower held after the model stopped, before the episode was saved or discarded."""
    editable: bool = False
    """Only the latest ended trial, until the next Start, takes a new result, labels or note."""


class ModelScore(BaseModel):
    """One model's score in one evaluation; ``slot`` is its place in the pick order (its colour)."""

    model_id: UUID
    slot: int
    successes: int
    n: int
    """Scored trials."""
    planned: int
    skipped: int
    items_succeeded: int = 0
    """Total items succeeded across scored trials (multi-eval)."""
    items_total: int = 0
    """Total items evaluated across scored trials (multi-eval)."""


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
    multi_eval: MultiEvalConfig | None = None
    """Multi-eval configuration; ``None`` for standard single pass/fail evaluations."""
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
    draft_id: UUID | None = None
    """The setup draft it was started from."""
    clone_of: UUID | None = None
    """The evaluation it runs again."""
    scene_set_origin_id: str | None = None
    """The scene set it was made from, kept when that set is deleted: the key scores are grouped by."""
    scene_set_name: str = ""
    """The set's name when the evaluation was started."""
    finished_early: bool = False
    """Finished with trials still pending."""
    model_scores: list[ModelScore] = Field(default_factory=list)
    """One per model, in slot order."""


LivePhase = Literal["preparing", "starting", "running", "stopping", "saving"]
"""``preparing`` (loading dataset and model); ``starting`` (until the session acknowledges episode and control);
``running`` (the model drives, the clock runs); ``stopping`` (until the follower holds); ``saving`` (the episode)."""

StopReason = Literal["success", "fail", "abort", "time_limit"]


class LiveTrial(BaseModel):
    """What the trial in progress is doing right now; the run page follows it."""

    index: int
    attempt: int
    session_id: str
    phase: LivePhase
    since: UTCDatetime
    """When this phase began."""
    control_acked_at: UTCDatetime | None = None
    held_at: UTCDatetime | None = None
    stop_reason: StopReason | None = None


class Evaluation(EvaluationSummary):
    live: LiveTrial | None = None
    """The trial in progress in this process; ``None`` between trials."""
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
        editable = latest_editable(self.trials)
        for trial in self.trials:
            # Any ended trial can be edited (labels, vibe, score, note) when no trial is currently running.
            trial.editable = (editable is not None and trial.status in {"stopped", "scored"}) or (
                trial.index == editable
            )
        self.model_scores = model_scores(self.models, self.trials, self.multi_eval)
        return self


def model_scores(
    models: list[EvaluationModel],
    trials: list[EvaluationTrial],
    multi_eval: MultiEvalConfig | None = None,
) -> list[ModelScore]:
    """Each model's score in pick order (its slot): scored trials, successes, trials planned to run, skipped."""
    scores = []
    for slot, model in enumerate(models):
        mine = [trial for trial in trials if trial_matches_slot(trial, slot, model)]
        scored = [trial for trial in mine if trial.status == "scored" and trial.result is not None]
        skipped = sum(trial.status == "skipped" for trial in mine)
        items_succeeded = 0
        items_total = 0
        if multi_eval is not None:
            for trial in scored:
                target = trial_target_count(multi_eval, trial.scene_id)
                items = normalize_item_outcomes(trial.item_outcomes, target_count=target, pad_missing_as_fail=True)
                items_succeeded += sum(o == "success" for o in items)
                items_total += len(items)
        scores.append(
            ModelScore(
                model_id=model.model_id,
                slot=slot,
                successes=sum(trial.result == "success" for trial in scored),
                n=len(scored),
                planned=len(mine) - skipped,
                skipped=skipped,
                items_succeeded=items_succeeded,
                items_total=items_total,
            )
        )
    return scores


def latest_editable(trials: list[EvaluationTrial]) -> int | None:
    """The one trial whose result, labels and note may still change: the latest that ended, until another starts.

    None while a trial runs, or once a trial started after the latest one ended.
    """
    if any(trial.status == "running" for trial in trials):
        return None
    ended = [trial for trial in trials if trial.status in {"stopped", "scored"} and trial.ended_at is not None]
    if not ended:
        return None
    latest = max(ended, key=lambda trial: trial.ended_at)  # type: ignore[arg-type, return-value]
    ended_at = latest.ended_at
    assert ended_at is not None  # noqa: S101 - filtered above
    if any(trial.started_at is not None and trial.started_at > ended_at for trial in trials if trial is not latest):
        return None
    return latest.index


class TrialPrepare(BaseModel):
    session_id: str = Field(description="The live runtime session to run the trial in")


class PreparedTrial(BaseModel):
    """The trial's dataset and model are loaded in the session: Start can follow."""

    trial: EvaluationTrial
    model: SessionModel
    prepare_token: str
    """Start must send it back. It binds the follower, the environment load, the session, the model and the
    recording this Prepare checked; any reload (in place too) makes it stale (``409 model_not_ready``)."""


StartRequestId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{8,48}$")]


class TrialStart(BaseModel):
    session_id: str = Field(description="The live runtime session to run the trial in")
    attempt: Annotated[
        int | None,
        Field(ge=0, description="The trial's ``attempt`` as the client read it; refused (``stale_attempt``) if not"),
    ] = None
    request_id: StartRequestId = Field(
        description=(
            "A new id the client makes for this Start before sending it, and keeps: an abort naming it wins even "
            "if it arrives first. One per Start; a retry is a new id."
        )
    )
    prepare_token: str = Field(description="From the trial's Prepare (``PreparedTrial.prepare_token``)")


class TrialScore(BaseModel):
    """Score a trial: its result, and (if sent) its labels and note, all in one write."""

    model_config = ConfigDict(extra="forbid")

    result: TrialResult | None = Field(
        None,
        description=(
            "Success or Fail; null keeps the result of an already scored trial, "
            "or derives it from item_outcomes in multi-eval"
        ),
    )
    attempt: Annotated[
        int, Field(ge=1, description="The attempt scored (``EvaluationTrial.attempt``); refused if another started")
    ]
    label_ids: list[UUID] | None = Field(None, description="Every label the trial carries; left out, kept")
    add_label_ids: list[UUID] = Field(default_factory=list, description="Labels to put on (with no ``label_ids``)")
    remove_label_ids: list[UUID] = Field(default_factory=list, description="Labels to take off (with no ``label_ids``)")
    notes: Annotated[str | None, Field(max_length=5000)] = Field(None, description="Left out, the note is kept")
    vibe_score: Annotated[int | None, Field(ge=1, le=5)] = Field(
        None, description="Optional 1-5 vibe rating; omitted keeps existing, explicit null clears when sent"
    )
    item_outcomes: Annotated[list[TrialResult] | None, Field(max_length=MAX_MULTI_EVAL_ITEMS)] = Field(
        None,
        description=(
            "Multi-eval ordered per-item outcomes; when omitted on finalize, existing live-tallied items are finalized"
        ),
    )

    @model_validator(mode="after")
    def _one_way_to_set_labels(self) -> TrialScore:
        if self.label_ids is not None and (self.add_label_ids or self.remove_label_ids):
            raise ValueError("Send label_ids, or add_label_ids and remove_label_ids, not both")
        if set(self.add_label_ids) & set(self.remove_label_ids):
            raise ValueError("A label cannot be put on and taken off at once")
        return self


class TrialAttempt(BaseModel):
    """Which attempt an Abort or a retry is for: refused once the trial is scored or another attempt started.

    An Abort may name the Start instead (``request_id``): it then wins over that Start wherever it is, and holds
    ``session_id``'s follower if the Start never handed over.
    """

    model_config = ConfigDict(extra="forbid")

    attempt: Annotated[int | None, Field(ge=1)] = None
    request_id: StartRequestId | None = None
    session_id: str | None = None

    @model_validator(mode="after")
    def _names_something(self) -> TrialAttempt:
        if self.attempt is None and self.request_id is None:
            raise ValueError("Send the attempt, or the Start's request_id")
        return self


class TrialAnnotation(BaseModel):
    """Labels on or off, or the note, of one attempt of a trial, without stopping or scoring it.

    Labels go on and off one by one, so a late request never undoes another label (the Timeout the time limit adds).
    """

    model_config = ConfigDict(extra="forbid")

    attempt: Annotated[int, Field(ge=1, description="The attempt the operator labelled; refused once another starts")]
    add_label_ids: list[UUID] = Field(default_factory=list)
    remove_label_ids: list[UUID] = Field(default_factory=list)
    notes: Annotated[str | None, Field(max_length=5000)] = None
    vibe_score: Annotated[int | None, Field(ge=1, le=5)] = Field(
        None, description="Optional 1-5 vibe rating; omitted keeps existing, explicit null clears when sent"
    )
    item_outcomes: Annotated[list[TrialResult] | None, Field(max_length=MAX_MULTI_EVAL_ITEMS)] = Field(
        None, description="Multi-eval live per-item tally updated while the trial runs or while editable"
    )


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
    items_succeeded: int = 0
    """Total items succeeded across scored trials (multi-eval)."""
    items_total: int = 0
    """Total items evaluated across scored trials (multi-eval)."""
    item_success_rate: float | None = None
    """``items_succeeded / items_total`` across scored trials (multi-eval); ``None`` when ``items_total`` is 0."""
    item_ci_low: float | None = None
    item_ci_high: float | None = None
    """95 % Wilson score interval on ``items_succeeded / items_total``."""
    avg_items_succeeded: float | None = None
    """Mean items succeeded per scored trial (multi-eval)."""


class ModelSceneResult(SuccessStats):
    model_id: UUID
    slot: int | None = None
    scene_id: str
    skipped: int = 0
    """Trials skipped (their model was skipped); never part of ``n`` or ``planned`` runs."""


class ModelResult(SuccessStats):
    model_id: UUID
    slot: int | None = None
    name: str
    trained_on_set: bool = False
    """The model was trained on recordings of this evaluation's scene set."""
    skipped: int = 0
    not_run: int = 0
    """Trials neither scored nor skipped: still pending, or stopped without a result."""


class EvaluationResults(BaseModel):
    evaluation_id: UUID
    cells: list[ModelSceneResult]
    """One per model and scene, in the order of ``models`` then ``scenes``."""
    models: list[ModelResult]


RecordingsOnDelete = Literal["keep", "delete"]
"""What deleting an evaluation does to its recordings: ``keep`` (default) keeps the dataset as
``kind=evaluation``; ``delete`` is refused in v1 (``ownership_unknown``)."""
