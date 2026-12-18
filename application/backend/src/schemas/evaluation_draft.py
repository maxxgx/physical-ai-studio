"""Evaluation setup drafts, saved by the server under an id the client picks.

Setup autosaves its draft with ``PUT``; ``start`` turns it into an evaluation and its recording in one step, keyed
by the draft's id, so a second Start returns the same evaluation. A started draft is read-only: a change is a
Duplicate (a new id and a ``PUT`` of a copied body). A draft is saved as typed, so it may be incomplete;
``problems`` says what Start would refuse, by field.
"""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID  # noqa: TC003 - pydantic resolves annotations at runtime

from pydantic import BaseModel, ConfigDict, Field

from schemas.base import UTCDatetime
from schemas.evaluation import MAX_LABELS, EvaluationControl, LabelColor, LabelWrite, MultiEvalConfig, ScheduleOrder
from schemas.model_export import VariantId
from schemas.runtime_session import ExecutionConfig


class DraftModel(BaseModel):
    """A model picked in setup; its place in the list is its slot."""

    model_id: UUID
    backend: str
    variant: VariantId = "original"
    device: str | None = Field(None, description="None runs it on the draft's ``device``")
    color: LabelColor | None = Field(
        None, description="Optional custom colour for this model; None uses the default slot colour"
    )
    execution: ExecutionConfig | None = Field(
        None,
        description="Per-model execution override; None runs it with the draft's ``control.execution``",
    )


class SceneSetSource(BaseModel):
    """The scenes of a reusable scene set, as they are when the evaluation starts."""

    source: Literal["set"] = "set"
    scene_set_id: UUID


class SnapshotSource(BaseModel):
    """The scenes an earlier evaluation ran (Run again, as run then)."""

    source: Literal["snapshot"] = "snapshot"
    evaluation_id: UUID


DraftScenes = Annotated[SceneSetSource | SnapshotSource, Field(discriminator="source")]


class EvaluationDraftBody(BaseModel):
    """Setup as the operator left it. Saved as typed; Start checks it (see ``EvaluationDraft.problems``)."""

    # One schema for reading and writing: clients send a draft's body back as they read it.
    model_config = ConfigDict(json_schema_mode_override="validation")

    models: Annotated[list[DraftModel], Field(max_length=16)] = Field(
        default_factory=list, description="In pick order (the order is the slot); Start takes at most 4"
    )
    device: str = Field("auto", description="``auto``, ``CPU``, ``GPU``, ...: for every model whose device is null")
    scenes: DraftScenes | None = None
    environment_id: UUID | None = Field(
        None, description="The robot: only ever set by the operator or a clone, never by picking something else"
    )
    trials_per_scene: Annotated[int, Field(ge=1, le=100, description="Trials of each model on each scene")] = 1
    order: ScheduleOrder = "blocked"
    time_limit_s: Annotated[float | None, Field(gt=0, le=3600)] = 60
    labels: Annotated[list[LabelWrite], Field(max_length=MAX_LABELS)] = Field(
        default_factory=list,
        description="A reserved key (S, F, E, N, R, C) is refused at once (422); clashes are reported as problems",
    )
    control: EvaluationControl = EvaluationControl()
    multi_eval: MultiEvalConfig | None = Field(
        None, description="Enable multi-eval (multiple pass/fail items per trial); null = standard single pass/fail"
    )
    clone_of: UUID | None = Field(None, description="The evaluation this draft runs again")
    notes: str = ""


DraftProblemCode = Literal[
    "no_models",
    "too_many_models",
    "duplicate_model",
    "model_not_found",
    "model_export_missing",
    "model_not_rtc",
    "no_scenes",
    "scene_set_not_found",
    "no_environment",
    "environment_not_found",
    "label_name_duplicate",
    "label_name_reserved",
    "label_key_duplicate",
]


class DraftProblem(BaseModel):
    """Something Start would refuse, beside the field it is about."""

    field: str
    """``models``, ``models[1]``, ``labels[2].key``, ``labels[3].name``, ``environment_id``, ``scenes``."""
    code: DraftProblemCode
    message: str


class EvaluationDraft(BaseModel):
    id: UUID
    project_id: UUID
    body: EvaluationDraftBody
    submitted_evaluation_id: UUID | None = None
    """Set once started: the draft is then read-only."""
    body_hash: str = ""
    """Of the body as saved: Start must send the hash of the body the client last saw acknowledged
    (``DraftStart``), so a body saved meanwhile (another tab) is never started unseen."""
    problems: list[DraftProblem] = Field(default_factory=list)
    created_at: UTCDatetime | None = None
    updated_at: UTCDatetime | None = None


class DraftStart(BaseModel):
    """What Start of a draft names: the body it acknowledged."""

    body_hash: str = Field(
        description="``EvaluationDraft.body_hash`` of the save the client last saw; else 409 ``draft_changed``"
    )


class SceneSetChange(BaseModel):
    """Whether the scene set changed since the evaluation ran: *As run then · 3 | As it is now · 2*."""

    changed: bool
    as_run: int
    """Scenes the evaluation ran."""
    now: int | None
    """Scenes in the set now; ``None`` when the set was deleted."""


class RunAgainDraft(EvaluationDraft):
    """A new draft cloning an evaluation: its scenes (as a snapshot), models, format, device, control and labels."""

    scene_set: SceneSetChange


class StartRefused(BaseModel):
    """The body of a ``400`` from ``start``: every problem, by field."""

    error_code: str
    message: str
    http_status: int
    problems: list[DraftProblem]


class StartFailed(BaseModel):
    """The body of ``409 start_failed``: the follower holds, the trial stays pending with the same attempt."""

    error_code: Literal["start_failed"]
    message: str
    http_status: int
    half: Literal["episode", "control"]
