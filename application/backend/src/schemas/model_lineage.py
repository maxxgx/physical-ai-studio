"""The project's model lineage: every model with its parent, training data, data mix and one evaluation's score."""

from typing import Literal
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
    """The model's success in the selected evaluation, over its scored trials."""

    successes: int
    n: int
    """Scored trials; aborted attempts never count."""
    success_rate: float | None
    planned: int
    aborted: int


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
    score: LineageScore | None = Field(None, description="None when the model is not in the selected evaluation")


class LineageEvaluation(BaseModel):
    id: UUID
    name: str
    status: str
    created_at: UTCDatetime | None = None
    model_ids: list[UUID]


class ModelLineage(BaseModel):
    """Every model of the project, scored from at most one evaluation, so numbers from two runs never mix."""

    evaluation: LineageEvaluation | None
    nodes: list[LineageNode]


class ModelParentUpdate(BaseModel):
    """Set or clear the model's parent. Only lineage changes: never the weights or past scores."""

    parent_model_id: UUID | None
