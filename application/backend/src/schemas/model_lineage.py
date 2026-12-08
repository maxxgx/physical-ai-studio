"""The project's model lineage: every model with its ancestry, training data, data mix and its latest score on one
scene set."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from schemas.base import UTCDatetime


class DataMix(BaseModel):
    """How the episodes of the model's dataset were recorded, counted from their tags (``episode_kinds.py``).

    A composition, not training exposure: a snapshot holds the validation episodes too, and the dataset an imported
    model is linked to may never have trained it.
    """

    total: int
    """Episodes in the training snapshot, or in the linked dataset as it is now; 0 when nothing was ever recorded in
    the linked dataset (no ``meta/info.json``), which is where ``models import-dir`` and HF imports usually point."""
    sim_teleop: int = 0
    """Demonstrations on a simulated robot: teleop, or the simulation's scripted autopilot."""
    real_teleop: int = 0
    """Demonstrations on a real robot."""
    model: int = 0
    """Episodes a model drove: evaluation trials and DAgger rollouts, on either robot."""
    unknown: int = 0
    """Episodes without a tag: recorded before tagging, imported, or recorded outside a session."""
    source: Literal["snapshot", "dataset"]
    """Counted over the model's training snapshot when it is still on disk, else over its dataset as it is now."""


class LineageScore(BaseModel):
    """The model's success in the latest evaluation on the selected scene set that scored it (≥1 scored trial)."""

    evaluation_id: UUID
    evaluation_at: UTCDatetime | None
    """When that evaluation started (else was created)."""
    finished: bool
    finished_early: bool
    successes: int
    n: int
    """Scored trials; aborted attempts never count."""
    planned: int
    trained_on_set: bool
    """The model was trained on recordings of this scene set."""


class ParentAncestry(BaseModel):
    """A recorded parent: ``parent_model_id``."""

    kind: Literal["parent"] = "parent"
    parent_model_id: UUID


class BaseAncestry(BaseModel):
    """No recorded parent, but the policy only fine-tunes from a pretrained base, so the model descends from it.

    Always a gap: the direct parent is unknown. ``confirmed`` is the operator saying so (set by hand), never a parent.
    """

    kind: Literal["base"] = "base"
    base_id: str
    confirmed: bool = False
    confirmed_at: UTCDatetime | None = None


class UnknownAncestry(BaseModel):
    """No recorded parent, and the policy can train from scratch (ACT): where it came from is unknown."""

    kind: Literal["unknown"] = "unknown"


Ancestry = Annotated[ParentAncestry | BaseAncestry | UnknownAncestry, Field(discriminator="kind")]


class LineageNode(BaseModel):
    model_id: UUID
    name: str
    version: int
    policy: str
    created_at: UTCDatetime | None = None
    parent_model_id: UUID | None = Field(
        None, description="The model this one was trained or fine-tuned from; it may belong to another project"
    )
    dataset_id: UUID | None = None
    dataset_name: str | None = None
    snapshot_id: UUID | None = None
    train_steps: int | None = Field(
        None, description="Steps of its training job (last reported step, else the planned maximum); None if imported"
    )
    trained_in_studio: bool = Field(description="Whether a Studio training job made it (else it was imported)")
    data_mix: DataMix | None = Field(
        None,
        description=(
            "None without a linked dataset, or when its metadata or episode tags cannot be read; a linked dataset "
            "with nothing recorded counts 0 episodes"
        ),
    )
    ancestry: Ancestry = Field(default_factory=UnknownAncestry)
    score: LineageScore | None = Field(
        None, description="None when no evaluation on the selected scene set scored the model"
    )


class LineageSceneSet(BaseModel):
    """A scene set the project's evaluations ran, keyed by its origin id (kept when the set is deleted)."""

    key: str
    name: str
    """Its name in the latest evaluation on it."""
    evaluations: int
    latest_at: UTCDatetime | None


class LineageBase(BaseModel):
    """A pretrained checkpoint models of its policy fine-tune from."""

    id: str
    """The checkpoint's Hub id, ``lerobot/pi05_base``."""
    name: str
    policy: str


class ModelLineage(BaseModel):
    """Every model of the project, each scored from its latest evaluation on one scene set."""

    scene_sets: list[LineageSceneSet]
    selected_scene_set: str | None
    bases: list[LineageBase]
    """Only bases that some node descends from."""
    nodes: list[LineageNode]


class ModelParentUpdate(BaseModel):
    """Set or clear the model's parent. Only lineage changes: never the weights or past scores.

    Setting a parent clears a confirmed base.
    """

    parent_model_id: UUID | None


class ModelBaseUpdate(BaseModel):
    """Confirm (or, as Undo, unconfirm) that a model with no recorded parent descends from its policy's base.

    Never records a parent: refused (``has_parent``) for a model that has one.
    """

    confirmed: bool
