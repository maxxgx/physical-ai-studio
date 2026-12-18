"""Add multi-eval support: ``evaluations.multi_eval`` JSON config and ``evaluation_trials.item_outcomes`` JSON list.

Added with SQLite's own ``ALTER TABLE`` in one explicit transaction, matching ``f3c2d9a1e4b8``.
"""

import sqlite3

import sqlalchemy as sa

from alembic import op

revision = "a9d4e7c2b1f6"
down_revision = "f3c2d9a1e4b8"
branch_labels = None
depends_on = None


def _begin() -> sa.Connection:
    connection = op.get_bind()
    raw = connection.connection.dbapi_connection
    if isinstance(raw, sqlite3.Connection) and not raw.in_transaction:
        connection.exec_driver_sql("BEGIN")
    return connection


def upgrade() -> None:
    """Add nullable ``multi_eval`` and ``item_outcomes`` JSON columns for multi-eval mode."""
    _begin()
    op.execute("ALTER TABLE evaluations ADD COLUMN multi_eval JSON")
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN item_outcomes JSON")


def downgrade() -> None:
    """Drop ``multi_eval`` and ``item_outcomes`` columns."""
    _begin()
    op.execute("ALTER TABLE evaluation_trials DROP COLUMN item_outcomes")
    op.execute("ALTER TABLE evaluations DROP COLUMN multi_eval")
