from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, computed_field, field_validator

from settings import get_settings

from .base import BaseIDModel, UTCDatetime

DatasetKind = Literal["training", "evaluation", "model_link"]
"""``training``: recorded or imported to train on; ``evaluation``: an evaluation's recordings (read-only, never a
tab); ``model_link``: an empty dataset an imported model points at, kept because deleting it deletes the model."""


class EpisodeVideo(BaseModel):
    start: float
    end: float
    path: str


class EpisodeInfo(BaseModel):
    episode_index: int
    tasks: list[str]
    length: int
    fps: int
    videos: dict[str, EpisodeVideo]


class Episode(BaseModel):
    episode_index: int
    length: int
    fps: int
    tasks: list[str]
    actions: list[list[float]]
    action_keys: list[str]
    videos: dict[str, EpisodeVideo]


class LeRobotDatasetInfo(BaseModel):
    root: str
    repo_id: str
    total_episodes: int
    total_frames: int
    features: list[str]
    fps: int
    robot_type: str


class DatasetOrigin(BaseModel):
    """The evaluation an evaluation recording belongs, or belonged, to."""

    evaluation_id: UUID
    evaluation_started_at: UTCDatetime | None = None
    scene_set_id: str | None = None
    """The scene set's origin id, kept when the set is deleted."""
    scene_set_name: str | None = None
    evaluation_deleted: bool = False
    """The evaluation was deleted and its recordings kept."""


class Dataset(BaseIDModel):
    name: str = "Default Name"
    default_task: str
    project_id: Annotated[UUID, Field(description="Unique identifier")]
    environment_id: Annotated[UUID, Field(description="Unique identifier")]
    kind: DatasetKind = Field("training", description="Only ``training`` can be created with ``POST /api/dataset``")
    origin: DatasetOrigin | None = Field(None, description="Set for an evaluation recording that has an evaluation")

    @field_validator("kind", mode="before")
    @classmethod
    def _unset_kind_is_training(cls, kind: object) -> object:
        """A row read before its insert set the column default has no kind yet: training data."""
        return "training" if kind is None else kind

    @computed_field(description="Whether episodes and name are locked: every kind but ``training``")  # type: ignore[prop-decorator]
    @property
    def read_only(self) -> bool:
        """Output only: a client never sends it (``POST /api/dataset`` ignores it)."""
        return self.kind != "training"

    @property
    def path(self) -> str:
        """On-disk location, derived from the dataset id under the configured datasets directory."""
        return str(get_settings().datasets_dir / str(self.id))

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "fec4a691-76ee-4f66-8dea-aad3110e16d6",
                "name": "Collect blocks",
                "default_task": "Collect block",
                "project_id": "7b073838-99d3-42ff-9018-4e901eb047fc",
                "environment_id": "e7d4bef8-158d-6c1g-c435-20ffb2chc675",
            }
        }
    }


class Snapshot(BaseIDModel):
    path: str
    dataset_id: Annotated[UUID, Field(description="Dataset Unique Identifier")]
    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "7b073838-99d3-42ff-9018-4e901eb047fc",
                "dataset_id": "fec4a691-76ee-4f66-8dea-aad3110e16d6",
                "path": "/some/path/to/snapshot",
            }
        }
    }


EvaluationRecordingStatus = Literal["linked", "unlinked", "from_deleted"]
"""``linked``: its evaluation exists; ``unlinked``: no evaluation ever owned it; ``from_deleted``: its evaluation was
deleted and the recordings kept."""


class EvaluationRecording(BaseModel):
    """One evaluation recording, for the project's Evaluation recordings list."""

    dataset: Dataset
    episodes: int
    size_bytes: int
    status: EvaluationRecordingStatus
    evaluation_id: UUID | None
