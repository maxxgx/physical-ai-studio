"""Score evaluation trials Success or Fail, with the evaluation's own labels and a note.

The prototype scored a trial with one of the evaluation's outcomes (the booth's list: success, wrong box, ...), and
recorded grasp attempts, the release time and human touch. Each evaluation now has its own labels; a trial has a
result (``success`` or ``fail``), any number of labels and a note. An outcome that counted as a success becomes the
result Success; any other becomes Fail with a label of its name (and human touch the label Human touch). Grasp
attempts and release times are dropped.

Columns are added and dropped with SQLite's own ``ALTER TABLE``: a batch copy of ``evaluations`` or
``evaluation_trials`` would drop the table, and with foreign keys on that deletes the rows that reference it.
"""

import json
import uuid

import sqlalchemy as sa

from alembic import op

revision = "a4c8e1f2b753"
down_revision = "e7a1c3d5f902"
branch_labels = None
depends_on = None

_COLORS = ["blue", "orange", "purple", "teal", "red", "green", "yellow", "gray"]
_TIMEOUT = "timeout"


def _label_name(outcome: str) -> str:
    return outcome[:1].upper() + outcome[1:]


def upgrade() -> None:
    """Add labels, results and aborted attempts; convert the outcomes; drop what the generic path no longer has."""
    op.create_table(
        "evaluation_labels",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("evaluation_id", sa.Text(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("color", sa.String(length=16), nullable=False),
        sa.Column("key", sa.String(length=8), nullable=True),
        sa.Column("builtin", sa.String(length=16), nullable=True),
        sa.ForeignKeyConstraint(["evaluation_id"], ["evaluations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_evaluation_labels_evaluation_id", "evaluation_labels", ["evaluation_id"], unique=False)
    op.create_table(
        "evaluation_trial_labels",
        sa.Column("evaluation_id", sa.Text(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("label_id", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["evaluation_id", "position"],
            ["evaluation_trials.evaluation_id", "evaluation_trials.position"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(["label_id"], ["evaluation_labels.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("evaluation_id", "position", "label_id"),
    )
    op.create_index("ix_evaluation_trial_labels_label_id", "evaluation_trial_labels", ["label_id"], unique=False)
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN result VARCHAR(16)")
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN aborts INTEGER NOT NULL DEFAULT 0")

    connection = op.get_bind()
    for evaluation_id, outcomes_json in connection.execute(sa.text("SELECT id, outcomes FROM evaluations")).all():
        outcomes = json.loads(outcomes_json) if isinstance(outcomes_json, str) else (outcomes_json or [])
        successful = {o["name"] for o in outcomes if o.get("success")}
        labels: dict[str, str] = {}  # outcome name -> label id

        def label(name: str, labels: dict[str, str] = labels, evaluation_id: str = evaluation_id) -> str:
            if name not in labels:
                labels[name] = str(uuid.uuid4())
                connection.execute(
                    sa.text(
                        "INSERT INTO evaluation_labels (id, evaluation_id, position, name, color, key, builtin) "
                        "VALUES (:id, :evaluation_id, :position, :name, :color, NULL, :builtin)"
                    ),
                    {
                        "id": labels[name],
                        "evaluation_id": evaluation_id,
                        "position": len(labels) - 1,
                        "name": _label_name(name),
                        "color": "gray" if name == _TIMEOUT else _COLORS[(len(labels) - 1) % len(_COLORS)],
                        "builtin": _TIMEOUT if name == _TIMEOUT else None,
                    },
                )
            return labels[name]

        for outcome in outcomes:
            if outcome["name"] not in successful:
                label(outcome["name"])
        label(_TIMEOUT)
        trials = connection.execute(
            sa.text("SELECT position, outcome, human_touch FROM evaluation_trials WHERE evaluation_id = :id"),
            {"id": evaluation_id},
        ).all()
        for position, outcome, human_touch in trials:
            carried: list[str] = []
            if outcome is not None:
                result = "success" if outcome in successful else "fail"
                connection.execute(
                    sa.text(
                        "UPDATE evaluation_trials SET result = :result WHERE evaluation_id = :id AND position = :p"
                    ),
                    {"result": result, "id": evaluation_id, "p": position},
                )
                if result == "fail":
                    carried.append(label(outcome))
            if human_touch and outcome != "human touch":
                carried.append(label("human touch"))
            for label_id in carried:
                connection.execute(
                    sa.text(
                        "INSERT INTO evaluation_trial_labels (evaluation_id, position, label_id) "
                        "VALUES (:id, :p, :label_id)"
                    ),
                    {"id": evaluation_id, "p": position, "label_id": label_id},
                )

    for column in ("outcome", "grasp_attempts", "time_to_release_s", "human_touch"):
        op.execute(f"ALTER TABLE evaluation_trials DROP COLUMN {column}")
    op.execute("ALTER TABLE evaluations DROP COLUMN outcomes")


def downgrade() -> None:
    """Back to outcomes: Success, and one outcome per label; a failed trial takes its first label, else ``fail``."""
    op.execute("ALTER TABLE evaluations ADD COLUMN outcomes JSON NOT NULL DEFAULT '[]'")
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN outcome VARCHAR(64)")
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN grasp_attempts INTEGER")
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN time_to_release_s FLOAT")
    op.execute("ALTER TABLE evaluation_trials ADD COLUMN human_touch BOOLEAN NOT NULL DEFAULT 0")

    connection = op.get_bind()
    for (evaluation_id,) in connection.execute(sa.text("SELECT id FROM evaluations")).all():
        names = {
            label_id: name.lower()
            for label_id, name in connection.execute(
                sa.text("SELECT id, name FROM evaluation_labels WHERE evaluation_id = :id ORDER BY position"),
                {"id": evaluation_id},
            ).all()
        }
        outcomes = [{"name": "success", "success": True}, {"name": "fail", "success": False}]
        outcomes += [{"name": name, "success": False} for name in names.values() if name not in {"success", "fail"}]
        connection.execute(
            sa.text("UPDATE evaluations SET outcomes = :outcomes WHERE id = :id"),
            {"outcomes": json.dumps(outcomes), "id": evaluation_id},
        )
        trials = connection.execute(
            sa.text("SELECT position, result FROM evaluation_trials WHERE evaluation_id = :id AND result IS NOT NULL"),
            {"id": evaluation_id},
        ).all()
        for position, result in trials:
            carried = [
                names[label_id]
                for (label_id,) in connection.execute(
                    sa.text(
                        "SELECT link.label_id FROM evaluation_trial_labels AS link "
                        "JOIN evaluation_labels AS label ON label.id = link.label_id "
                        "WHERE link.evaluation_id = :id AND link.position = :p ORDER BY label.position"
                    ),
                    {"id": evaluation_id, "p": position},
                ).all()
                if label_id in names
            ]
            outcome = "success" if result == "success" else next(iter(carried), "fail")
            connection.execute(
                sa.text(
                    "UPDATE evaluation_trials SET outcome = :outcome, human_touch = :touch "
                    "WHERE evaluation_id = :id AND position = :p"
                ),
                {"outcome": outcome, "touch": "human touch" in carried, "id": evaluation_id, "p": position},
            )

    op.drop_index("ix_evaluation_trial_labels_label_id", table_name="evaluation_trial_labels")
    op.drop_table("evaluation_trial_labels")
    op.drop_index("ix_evaluation_labels_evaluation_id", table_name="evaluation_labels")
    op.drop_table("evaluation_labels")
    op.execute("ALTER TABLE evaluation_trials DROP COLUMN aborts")
    op.execute("ALTER TABLE evaluation_trials DROP COLUMN result")
