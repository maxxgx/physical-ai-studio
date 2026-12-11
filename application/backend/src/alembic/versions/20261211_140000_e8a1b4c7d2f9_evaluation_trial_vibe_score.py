"""Add optional ``vibe_score`` (1-5) column to ``evaluation_trials``.

Added with SQLite's own ``ALTER TABLE`` in one explicit transaction, matching ``d4e2a8b6c1f3``.
"""

import sqlite3

import sqlalchemy as sa

from alembic import op

revision = "e8a1b4c7d2f9"
down_revision = "d4e2a8b6c1f3"
branch_labels = None
depends_on = None


def _begin() -> sa.Connection:
    connection = op.get_bind()
    raw = connection.connection.dbapi_connection
    if isinstance(raw, sqlite3.Connection) and not raw.in_transaction:
        connection.exec_driver_sql("BEGIN")
    return connection


def upgrade() -> None:
    """Add nullable ``vibe_score`` integer column to ``evaluation_trials``."""
    _begin()
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN vibe_score INTEGER")


def downgrade() -> None:
    """Drop ``vibe_score`` from ``evaluation_trials``."""
    _begin()
    op.execute("ALTER TABLE evaluation_trials DROP COLUMN vibe_score")
