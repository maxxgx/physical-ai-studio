"""Add optional ``model_slot`` column to ``evaluation_trials`` for same-model multi-execution comparisons.

Added with SQLite's own ``ALTER TABLE`` in one explicit transaction, matching ``e8a1b4c7d2f9``.
"""

import sqlite3

import sqlalchemy as sa

from alembic import op

revision = "f3c2d9a1e4b8"
down_revision = "e8a1b4c7d2f9"
branch_labels = None
depends_on = None


def _begin() -> sa.Connection:
    connection = op.get_bind()
    raw = connection.connection.dbapi_connection
    if isinstance(raw, sqlite3.Connection) and not raw.in_transaction:
        connection.exec_driver_sql("BEGIN")
    return connection


def upgrade() -> None:
    """Add nullable ``model_slot`` integer column to ``evaluation_trials``."""
    _begin()
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN model_slot INTEGER")


def downgrade() -> None:
    """Drop ``model_slot`` from ``evaluation_trials``."""
    _begin()
    op.execute("ALTER TABLE evaluation_trials DROP COLUMN model_slot")
