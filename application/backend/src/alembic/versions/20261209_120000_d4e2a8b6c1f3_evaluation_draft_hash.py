"""Evaluations keep the hash of the draft body they were started from.

- ``evaluations.draft_hash``: the ``body_hash`` of the setup draft as Start consumed it. A repeated Start is the same
  evaluation only with that hash. Backfilled from each consumed draft's stored body (a submitted draft is
  read-only, so it is the body that started).

Added with SQLite's own ``ALTER TABLE``, as in ``c9d3f1a7e254``. One explicit transaction.
"""

import hashlib
import json
import sqlite3

import sqlalchemy as sa

from alembic import op

revision = "d4e2a8b6c1f3"
down_revision = "c9d3f1a7e254"
branch_labels = None
depends_on = None


def _begin() -> sa.Connection:
    connection = op.get_bind()
    raw = connection.connection.dbapi_connection
    if isinstance(raw, sqlite3.Connection) and not raw.in_transaction:
        connection.exec_driver_sql("BEGIN")
    return connection


def _hash(body: object) -> str:
    """As ``services.evaluation_drafts.body_hash``: keys sorted, compact."""
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def upgrade() -> None:
    """Add the column and fill it for every evaluation started from a draft that still exists."""
    connection = _begin()
    op.execute("ALTER TABLE evaluations ADD COLUMN draft_hash VARCHAR(64)")
    rows = connection.execute(
        sa.text(
            "SELECT e.id, d.body FROM evaluations e JOIN evaluation_drafts d "
            "ON d.id = e.draft_id AND d.submitted_evaluation_id = e.id"
        )
    ).fetchall()
    for evaluation_id, body in rows:
        stored = json.loads(body) if isinstance(body, str) else body
        connection.execute(
            sa.text("UPDATE evaluations SET draft_hash = :hash WHERE id = :id"),
            {"hash": _hash(stored), "id": evaluation_id},
        )


def downgrade() -> None:
    """Drop the column."""
    _begin()
    op.execute("ALTER TABLE evaluations DROP COLUMN draft_hash")
