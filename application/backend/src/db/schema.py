from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.sql import func


class Base(DeclarativeBase):
    pass


class RemoteTrainerDB(Base):
    """A remote trainer endpoint configured for reuse across projects."""

    __tablename__ = "remote_trainers"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    connection_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    # Mode-specific fields (see schemas.remote_trainer.TrainerConnection).
    connection: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.current_timestamp(),
        onupdate=func.current_timestamp(),
    )


class ProjectDB(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    datasets: Mapped[list["DatasetDB"]] = relationship(
        "DatasetDB",
        back_populates="project",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    models: Mapped[list["ModelDB"]] = relationship(
        "ModelDB",
        back_populates="project",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    robots: Mapped[list["ProjectRobotDB"]] = relationship(
        "ProjectRobotDB",
        back_populates="project",
        cascade="all, delete-orphan",
    )
    cameras: Mapped[list["ProjectCameraDB"]] = relationship(
        "ProjectCameraDB",
        back_populates="project",
        cascade="all, delete-orphan",
    )

    environments: Mapped[list["ProjectEnvironmentDB"]] = relationship(
        "ProjectEnvironmentDB",
        back_populates="project",
        cascade="all, delete-orphan",
    )


class ProjectRobotDB(Base):
    __tablename__ = "project_robots"

    id: Mapped[UUID] = mapped_column(Text, primary_key=True, default=uuid4)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(255))
    type: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())

    project: Mapped["ProjectDB"] = relationship(back_populates="robots")


class ProjectCameraDB(Base):
    __tablename__ = "project_cameras"

    id: Mapped[UUID] = mapped_column(Text, primary_key=True, default=uuid4)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(255))
    driver: Mapped[str] = mapped_column(String(50))
    fingerprint: Mapped[str] = mapped_column(String(255))
    hardware_name: Mapped[str] = mapped_column(String(255), nullable=True)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())

    project: Mapped["ProjectDB"] = relationship(back_populates="cameras")


class ProjectEnvironmentDB(Base):
    __tablename__ = "project_environments"

    id: Mapped[UUID] = mapped_column(Text, primary_key=True, default=uuid4)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())

    project: Mapped["ProjectDB"] = relationship(back_populates="environments")
    datasets: Mapped[list["DatasetDB"]] = relationship(
        "DatasetDB",
        back_populates="environment",
    )
    robot_links: Mapped[list["EnvironmentRobotDB"]] = relationship(
        "EnvironmentRobotDB",
        back_populates="environment",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    camera_links: Mapped[list["EnvironmentCameraDB"]] = relationship(
        "EnvironmentCameraDB",
        back_populates="environment",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class EnvironmentRobotDB(Base):
    """Join table linking an environment to a robot, with its teleoperator configuration."""

    __tablename__ = "environment_robots"

    environment_id: Mapped[str] = mapped_column(
        ForeignKey("project_environments.id", ondelete="CASCADE"), primary_key=True
    )
    # NO ACTION (not CASCADE): a robot in use by an environment cannot be deleted. The check is
    # deferred to end-of-statement so project deletion (which cascades both environments and robots
    # in one statement) still succeeds.
    robot_id: Mapped[str] = mapped_column(ForeignKey("project_robots.id", ondelete="NO ACTION"), primary_key=True)
    tele_operator_type: Mapped[str] = mapped_column(String(16), nullable=False, default="none")
    tele_operator_robot_id: Mapped[str | None] = mapped_column(
        ForeignKey("project_robots.id", ondelete="NO ACTION"), nullable=True
    )

    environment: Mapped["ProjectEnvironmentDB"] = relationship("ProjectEnvironmentDB", back_populates="robot_links")
    robot: Mapped["ProjectRobotDB"] = relationship("ProjectRobotDB", foreign_keys=[robot_id], lazy="selectin")
    tele_operator_robot: Mapped["ProjectRobotDB | None"] = relationship(
        "ProjectRobotDB", foreign_keys=[tele_operator_robot_id], lazy="selectin"
    )


class EnvironmentCameraDB(Base):
    """Join table linking an environment to a camera."""

    __tablename__ = "environment_cameras"

    environment_id: Mapped[str] = mapped_column(
        ForeignKey("project_environments.id", ondelete="CASCADE"), primary_key=True
    )
    # NO ACTION (not CASCADE): a camera in use by an environment cannot be deleted. See EnvironmentRobotDB.
    camera_id: Mapped[str] = mapped_column(ForeignKey("project_cameras.id", ondelete="NO ACTION"), primary_key=True)

    environment: Mapped["ProjectEnvironmentDB"] = relationship("ProjectEnvironmentDB", back_populates="camera_links")
    camera: Mapped["ProjectCameraDB"] = relationship("ProjectCameraDB", lazy="selectin")


class DatasetDB(Base):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    path: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"))
    environment_id: Mapped[str] = mapped_column(ForeignKey("project_environments.id"))
    default_task: Mapped[str] = mapped_column(Text, nullable=False, default="")
    kind: Mapped[str] = mapped_column(String(16), nullable=False, default="training", server_default="training")
    """``training``, ``evaluation`` (an evaluation's recordings: read-only) or ``model_link``."""
    origin: Mapped[dict | None] = mapped_column(JSON, nullable=True, default=None)
    """For an evaluation recording: ``schemas.dataset.DatasetOrigin``, kept when the evaluation is deleted."""

    environment: Mapped["ProjectEnvironmentDB"] = relationship("ProjectEnvironmentDB", back_populates="datasets")
    project: Mapped["ProjectDB"] = relationship("ProjectDB", back_populates="datasets")
    models: Mapped[list["ModelDB"]] = relationship(
        "ModelDB",
        back_populates="dataset",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    snapshots: Mapped[list["SnapshotDB"]] = relationship(
        "SnapshotDB",
        back_populates="dataset",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class SnapshotDB(Base):
    __tablename__ = "snapshots"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=lambda: str(uuid4()))
    path: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"))
    dataset: Mapped["DatasetDB"] = relationship("DatasetDB", back_populates="snapshots")
    models: Mapped[list["ModelDB"]] = relationship(
        "ModelDB",
        back_populates="snapshot",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class ModelDB(Base):
    __tablename__ = "models"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    path: Mapped[str] = mapped_column(String(255), nullable=False)
    policy: Mapped[str] = mapped_column(String(255), nullable=False)
    properties: Mapped[JSON] = mapped_column(JSON(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id"), nullable=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"))
    snapshot_id: Mapped[str | None] = mapped_column(ForeignKey("snapshots.id"), nullable=True)
    parent_model_id: Mapped[str | None] = mapped_column(
        ForeignKey("models.id", ondelete="SET NULL"), nullable=True, default=None
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    train_job_id: Mapped[str | None] = mapped_column(
        ForeignKey("jobs.id", ondelete="SET NULL"), nullable=True, default=None
    )
    base_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    """The operator confirmed this parentless model descends from its policy's pretrained base; never a parent."""
    project: Mapped["ProjectDB"] = relationship("ProjectDB", back_populates="models")
    dataset: Mapped["DatasetDB | None"] = relationship("DatasetDB", back_populates="models")
    snapshot: Mapped["SnapshotDB | None"] = relationship("SnapshotDB", back_populates="models")
    training_job: Mapped["JobDB"] = relationship("JobDB", back_populates="model", foreign_keys=[train_job_id])


class JobDB(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid4()))
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"))
    type: Mapped[str] = mapped_column(String(64), nullable=False)
    progress: Mapped[int] = mapped_column(nullable=False)
    status: Mapped[str] = mapped_column(String(64), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    start_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    end_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    payload: Mapped[str] = mapped_column(JSON, nullable=False)
    extra_info: Mapped[str] = mapped_column(JSON, nullable=True)

    model: Mapped["ModelDB"] = relationship(
        "ModelDB",
        back_populates="training_job",
        foreign_keys="[ModelDB.train_job_id]",
        uselist=False,
        lazy="selectin",
    )


class SceneSetDB(Base):
    """A project's reusable scenes for evaluations (see ``schemas/evaluation.py``)."""

    __tablename__ = "scene_sets"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=lambda: str(uuid4()))
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    scenes: Mapped[list] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())


class EvaluationDB(Base):
    """An evaluation of models on a scene set, with its schedule of trials."""

    __tablename__ = "evaluations"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=lambda: str(uuid4()))
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    scene_set_id: Mapped[str | None] = mapped_column(ForeignKey("scene_sets.id", ondelete="SET NULL"), nullable=True)
    scenes: Mapped[list] = mapped_column(JSON, nullable=False)
    """The scene set's scenes when the evaluation was created; later edits to the set do not change it."""
    models: Mapped[list] = mapped_column(JSON, nullable=False)
    trials_per_scene: Mapped[int] = mapped_column(Integer, nullable=False)
    trial_order: Mapped[str] = mapped_column(String(16), nullable=False)
    time_limit_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    control: Mapped[dict] = mapped_column(JSON, nullable=False)
    after_trial: Mapped[str] = mapped_column(String(16), nullable=False)
    environment_id: Mapped[str | None] = mapped_column(
        ForeignKey("project_environments.id", ondelete="SET NULL"), nullable=True
    )
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    operator: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    draft_id: Mapped[str | None] = mapped_column(Text, nullable=True, unique=True, index=True, default=None)
    """The setup draft it was started from: Start's idempotency key."""
    draft_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    """The ``body_hash`` of that draft as Start consumed it: a repeated Start is this evaluation only with it."""
    clone_of: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    scene_set_origin_id: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    """The scene set it was made from; unlike ``scene_set_id``, kept when the set is deleted."""
    scene_set_name: Mapped[str] = mapped_column(String(255), nullable=False, default="", server_default="")
    finished_early: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    multi_eval: Mapped[dict | None] = mapped_column(JSON, nullable=True, default=None)
    """Optional multi-item scoring configuration (``schemas.evaluation.MultiEvalConfig``); null = standard pass/fail."""

    trials: Mapped[list["EvaluationTrialDB"]] = relationship(
        "EvaluationTrialDB",
        back_populates="evaluation",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="EvaluationTrialDB.position",
    )
    labels: Mapped[list["EvaluationLabelDB"]] = relationship(
        "EvaluationLabelDB",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="EvaluationLabelDB.position",
    )


class EvaluationLabelDB(Base):
    """A label of one evaluation; trials carry any number of them. Another evaluation's labels are its own rows."""

    __tablename__ = "evaluation_labels"
    __table_args__ = (
        UniqueConstraint("evaluation_id", "name_key", name="uq_evaluation_labels_name"),
        UniqueConstraint("evaluation_id", "key", name="uq_evaluation_labels_key"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=lambda: str(uuid4()))
    evaluation_id: Mapped[str] = mapped_column(ForeignKey("evaluations.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    """Where the label shows among the evaluation's labels."""
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    name_key: Mapped[str] = mapped_column(String(64), nullable=False)
    """The name trimmed and case-folded: unique within the evaluation, as ``key`` is."""
    color: Mapped[str] = mapped_column(String(16), nullable=False)
    key: Mapped[str | None] = mapped_column(String(8), nullable=True)
    builtin: Mapped[str | None] = mapped_column(String(16), nullable=True)
    """``timeout`` for the label the time limit adds; ``None`` for the operator's own."""


class EvaluationTrialDB(Base):
    """One trial of an evaluation: a model on a scene, recorded as one episode, scored by the operator."""

    __tablename__ = "evaluation_trials"

    evaluation_id: Mapped[str] = mapped_column(ForeignKey("evaluations.id", ondelete="CASCADE"), primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    """The trial's index in the schedule."""
    model_id: Mapped[str] = mapped_column(Text, nullable=False)
    """No foreign key: the trial keeps its model's id after the model is deleted."""
    model_slot: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    """Index into ``Evaluation.models`` (0..3) for multi-slot same-model runs; null falls back to model_id."""
    scene_id: Mapped[str] = mapped_column(String(64), nullable=False)
    repeat: Mapped[int] = mapped_column(Integer, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    result: Mapped[str | None] = mapped_column(String(16), nullable=True)
    """``success`` or ``fail`` once scored; an aborted attempt has none (see ``aborts``)."""
    aborts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    """Attempts of this trial aborted (not scored) before the one it has now."""
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    """How many times the trial started; a label or result sent for an earlier attempt is refused."""
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    """Goes up with every write of the trial or its labels: a client keeps the newer of two copies it holds."""
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    vibe_score: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    """Optional 1-5 subjective quality ('vibe') score set by the operator during or after the trial."""
    item_outcomes: Mapped[list | None] = mapped_column(JSON, nullable=True, default=None)
    """Ordered per-item outcomes (``["success" | "fail", ...]``) for multi-eval trials; null for standard trials."""
    episode_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ended_by: Mapped[str | None] = mapped_column(String(16), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    held_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    runtime: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    start_pose_offset: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    """Measured at Start against the scene's pose; null = not measured."""

    evaluation: Mapped["EvaluationDB"] = relationship("EvaluationDB", back_populates="trials")
    label_links: Mapped[list["EvaluationTrialLabelDB"]] = relationship(
        "EvaluationTrialLabelDB", cascade="all, delete-orphan", lazy="selectin"
    )


class EvaluationTrialLabelDB(Base):
    """A label a trial carries."""

    __tablename__ = "evaluation_trial_labels"
    __table_args__ = (
        ForeignKeyConstraint(
            ["evaluation_id", "position"],
            ["evaluation_trials.evaluation_id", "evaluation_trials.position"],
            ondelete="CASCADE",
        ),
    )

    evaluation_id: Mapped[str] = mapped_column(Text, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    label_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_labels.id", ondelete="CASCADE"), primary_key=True, index=True
    )


class EvaluationDraftDB(Base):
    """Evaluation setup as the operator left it, under the id the client chose (``schemas/evaluation_draft.py``)."""

    __tablename__ = "evaluation_drafts"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    body: Mapped[dict] = mapped_column(JSON, nullable=False)
    submitted_evaluation_id: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    """Set once started; no foreign key, so a draft stays read-only after its evaluation is deleted."""
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
