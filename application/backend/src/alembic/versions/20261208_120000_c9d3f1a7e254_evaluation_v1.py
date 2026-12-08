"""Evaluation v1: dataset kind and origin, setup drafts, a frozen scene-set identity, per-trial hold, runtime and
start-pose offset, and a model's confirmed base.

- ``datasets.kind`` (``training``, ``evaluation``, ``model_link``) and ``datasets.origin`` (JSON: the evaluation an
  evaluation recording belongs or belonged to). Every existing dataset is ``training``: old evaluation datasets are
  classified only by ``physicalai-studio datasets classify-recordings``, on ids the operator verified.
- ``evaluation_drafts``: setup as the operator left it, keyed by the client's id; ``submitted_evaluation_id`` once
  started.
- ``evaluations``: ``draft_id`` (unique: Start's idempotency key), ``clone_of``, ``scene_set_origin_id`` and
  ``scene_set_name`` (the set's identity, kept when the set is deleted; backfilled from ``scene_set_id`` and the set's
  name), ``finished_early``.
- ``evaluation_trials``: ``held_at``, ``runtime`` and ``start_pose_offset`` (JSON; null = not measured).
- ``models.base_confirmed_at``: the operator confirmed a parentless model descends from its policy's base. Never a
  parent.

Columns are added and dropped with SQLite's own ``ALTER TABLE`` (3.35 or newer), as in ``a4c8e1f2b753``: a batch copy
would drop and recreate tables that other rows reference. One explicit transaction: a failed upgrade leaves nothing.
"""

import sqlite3

import sqlalchemy as sa

from alembic import op

revision = "c9d3f1a7e254"
down_revision = "a4c8e1f2b753"
branch_labels = None
depends_on = None

_MIN_SQLITE = (3, 35, 0)


def _begin() -> sa.Connection:
    """The migration's connection, in an explicit transaction: SQLite runs DDL inside it and rolls it all back.

    Raises:
        RuntimeError: SQLite is older than 3.35 (no ``ALTER TABLE DROP COLUMN``); nothing has changed.
    """
    connection = op.get_bind()
    found = str(connection.exec_driver_sql("SELECT sqlite_version()").scalar())
    if tuple(int(part) for part in found.split(".")) < _MIN_SQLITE:
        raise RuntimeError(f"This migration needs SQLite 3.35 or newer, not {found}.")
    raw = connection.connection.dbapi_connection
    if isinstance(raw, sqlite3.Connection) and not raw.in_transaction:
        connection.exec_driver_sql("BEGIN")
    return connection


def upgrade() -> None:
    """Add the v1 columns and the drafts table; every dataset is training data."""
    _begin()
    op.execute("ALTER TABLE datasets ADD COLUMN kind VARCHAR(16) NOT NULL DEFAULT 'training'")
    op.execute("ALTER TABLE datasets ADD COLUMN origin JSON")

    op.create_table(
        "evaluation_drafts",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("project_id", sa.Text(), nullable=False),
        sa.Column("body", sa.JSON(), nullable=False),
        sa.Column("submitted_evaluation_id", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.current_timestamp(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.current_timestamp(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_evaluation_drafts_project_id", "evaluation_drafts", ["project_id"], unique=False)

    op.execute("ALTER TABLE evaluations ADD COLUMN draft_id TEXT")
    op.execute("ALTER TABLE evaluations ADD COLUMN clone_of TEXT")
    op.execute("ALTER TABLE evaluations ADD COLUMN scene_set_origin_id VARCHAR(64)")
    op.execute("ALTER TABLE evaluations ADD COLUMN scene_set_name VARCHAR(255) NOT NULL DEFAULT ''")
    op.execute("ALTER TABLE evaluations ADD COLUMN finished_early BOOLEAN NOT NULL DEFAULT 0")
    op.create_index("ix_evaluations_draft_id", "evaluations", ["draft_id"], unique=True)
    op.execute("UPDATE evaluations SET scene_set_origin_id = scene_set_id WHERE scene_set_id IS NOT NULL")
    op.execute(
        "UPDATE evaluations SET scene_set_name = "
        "COALESCE((SELECT scene_sets.name FROM scene_sets WHERE scene_sets.id = evaluations.scene_set_id), '')"
    )

    op.execute("ALTER TABLE evaluation_trials ADD COLUMN held_at DATETIME")
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN runtime JSON")
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN start_pose_offset JSON")

    op.execute("ALTER TABLE models ADD COLUMN base_confirmed_at DATETIME")


def downgrade() -> None:
    """Drop what ``upgrade`` added; no other row changes."""
    _begin()
    op.execute("ALTER TABLE models DROP COLUMN base_confirmed_at")
    for column in ("start_pose_offset", "runtime", "held_at"):
        op.execute(f"ALTER TABLE evaluation_trials DROP COLUMN {column}")
    op.drop_index("ix_evaluations_draft_id", table_name="evaluations")
    for column in ("finished_early", "scene_set_name", "scene_set_origin_id", "clone_of", "draft_id"):
        op.execute(f"ALTER TABLE evaluations DROP COLUMN {column}")
    op.drop_index("ix_evaluation_drafts_project_id", table_name="evaluation_drafts")
    op.drop_table("evaluation_drafts")
    for column in ("origin", "kind"):
        op.execute(f"ALTER TABLE datasets DROP COLUMN {column}")
