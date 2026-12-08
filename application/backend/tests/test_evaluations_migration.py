import json
import sqlite3
from pathlib import Path

import pytest
import sqlalchemy.exc

from alembic import command
from db.migration import MigrationManager
from settings import Settings


def test_evaluation_tables_upgrade_cascade_and_downgrade(tmp_path: Path) -> None:
    settings = Settings(STORAGE_DIR=tmp_path, DATABASE_FILE="test.db")
    configuration = MigrationManager(settings).get_alembic_config()
    command.upgrade(configuration, "e7a1c3d5f902")
    database = settings.data_dir / settings.database_file
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("INSERT INTO projects (id, name) VALUES ('p', 'Bucket')")
        connection.execute("INSERT INTO scene_sets (id, project_id, name, scenes) VALUES ('s', 'p', 'Spots', '[]')")
        connection.execute(
            "INSERT INTO evaluations (id, project_id, name, scene_set_id, scenes, models, trials_per_scene, "
            "trial_order, outcomes, control, after_trial, operator, notes, status) "
            "VALUES ('e', 'p', 'Friday', 's', '[]', '[]', 1, 'blocked', '[]', '{}', 'teleop', '', '', 'planned')"
        )
        connection.execute(
            "INSERT INTO evaluation_trials (evaluation_id, position, model_id, scene_id, repeat, prompt, status, "
            "human_touch, notes) VALUES ('e', 0, 'm', 'S1', 0, 'pick', 'pending', 0, '')"
        )
        # Deleting the scene set keeps the evaluation, which has its own copy of the scenes.
        connection.execute("DELETE FROM scene_sets WHERE id = 's'")
        assert connection.execute("SELECT scene_set_id FROM evaluations").fetchall() == [(None,)]
        connection.execute("DELETE FROM projects WHERE id = 'p'")
        assert connection.execute("SELECT COUNT(*) FROM evaluation_trials").fetchone() == (0,)
    command.downgrade(configuration, "b2c4e6f8a012")
    with sqlite3.connect(database) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not tables & {"scene_sets", "evaluations", "evaluation_trials"}


def test_outcomes_become_results_and_the_evaluations_own_labels_and_back(tmp_path: Path) -> None:
    settings = Settings(STORAGE_DIR=tmp_path, DATABASE_FILE="test.db")
    configuration = MigrationManager(settings).get_alembic_config()
    command.upgrade(configuration, "e7a1c3d5f902")
    database = settings.data_dir / settings.database_file
    outcomes = (
        '[{"name": "success", "success": true}, {"name": "wrong box", "success": false}, '
        '{"name": "timeout", "success": false}, {"name": "human touch", "success": false}]'
    )
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("INSERT INTO projects (id, name) VALUES ('p', 'Bucket')")
        connection.execute(
            "INSERT INTO evaluations (id, project_id, name, scenes, models, trials_per_scene, trial_order, outcomes, "
            "control, after_trial, operator, notes, status) "
            f"VALUES ('e', 'p', 'SPS', '[]', '[]', 1, 'blocked', '{outcomes}', '{{}}', 'teleop', '', '', 'running')"
        )
        for position, outcome, touch, notes in [
            (0, "success", 0, "clean"),
            (1, "wrong box", 1, ""),
            (2, "timeout", 0, ""),
            (3, None, 0, ""),
        ]:
            connection.execute(
                "INSERT INTO evaluation_trials (evaluation_id, position, model_id, scene_id, repeat, prompt, status, "
                "outcome, grasp_attempts, human_touch, notes) VALUES ('e', ?, 'm', 'S1', 0, 'pick', ?, ?, 2, ?, ?)",
                (position, "pending" if outcome is None else "scored", outcome, touch, notes),
            )

    command.upgrade(configuration, "a4c8e1f2b753")
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        labels = connection.execute(
            "SELECT id, name, builtin FROM evaluation_labels WHERE evaluation_id = 'e' ORDER BY position"
        ).fetchall()
        assert [(name, builtin) for _, name, builtin in labels] == [
            ("Wrong box", None),
            ("Timeout", "timeout"),
            ("Human touch", None),
        ]
        names = {label_id: name for label_id, name, _ in labels}
        trials = connection.execute(
            "SELECT position, result, aborts, notes FROM evaluation_trials ORDER BY position"
        ).fetchall()
        assert trials == [(0, "success", 0, "clean"), (1, "fail", 0, ""), (2, "fail", 0, ""), (3, None, 0, "")]
        links = connection.execute("SELECT position, label_id FROM evaluation_trial_labels").fetchall()
        assert sorted((position, names[label_id]) for position, label_id in links) == [
            (1, "Human touch"),
            (1, "Wrong box"),
            (2, "Timeout"),
        ]
        columns = {row[1] for row in connection.execute("PRAGMA table_info(evaluation_trials)")}
        assert not columns & {"outcome", "grasp_attempts", "time_to_release_s", "human_touch"}
        # The rewrite kept every row, and deleting the evaluation takes its labels and links with it.
        connection.execute("DELETE FROM evaluations WHERE id = 'e'")
        assert connection.execute("SELECT COUNT(*) FROM evaluation_labels").fetchone() == (0,)
        assert connection.execute("SELECT COUNT(*) FROM evaluation_trial_labels").fetchone() == (0,)
        connection.rollback()

    command.downgrade(configuration, "e7a1c3d5f902")
    with sqlite3.connect(database) as connection:
        trials = connection.execute(
            "SELECT position, outcome, human_touch FROM evaluation_trials ORDER BY position"
        ).fetchall()
        assert trials == [(0, "success", 0), (1, "wrong box", 1), (2, "timeout", 0), (3, None, 0)]
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not tables & {"evaluation_labels", "evaluation_trial_labels"}


def _legacy(tmp_path: Path, outcomes: str, trials: list[tuple[int, str | None, int]]):
    """A database at the prototype's revision with one evaluation scored with ``outcomes``."""
    settings = Settings(STORAGE_DIR=tmp_path, DATABASE_FILE="test.db")
    configuration = MigrationManager(settings).get_alembic_config()
    command.upgrade(configuration, "e7a1c3d5f902")
    database = settings.data_dir / settings.database_file
    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO projects (id, name) VALUES ('p', 'Bucket')")
        connection.execute(
            "INSERT INTO evaluations (id, project_id, name, scenes, models, trials_per_scene, trial_order, outcomes, "
            "control, after_trial, operator, notes, status) "
            f"VALUES ('e', 'p', 'SPS', '[]', '[]', 1, 'blocked', '{outcomes}', '{{}}', 'teleop', '', '', 'running')"
        )
        for position, outcome, touch in trials:
            connection.execute(
                "INSERT INTO evaluation_trials (evaluation_id, position, model_id, scene_id, repeat, prompt, status, "
                "outcome, human_touch, notes) VALUES ('e', ?, 'm', 'S1', 0, 'pick', ?, ?, ?, '')",
                (position, "pending" if outcome is None else "scored", outcome, touch),
            )
    return configuration, database


def _rate(database: Path, column: str, success: str) -> tuple[int, int]:
    with sqlite3.connect(database) as connection:
        rows = connection.execute(f"SELECT {column} FROM evaluation_trials WHERE {column} IS NOT NULL").fetchall()
    return sum(value == success for (value,) in rows), len(rows)


def test_a_failed_upgrade_leaves_nothing_behind_and_runs_again(tmp_path: Path) -> None:
    configuration, database = _legacy(tmp_path, '[{"name": "success", "success": true}]', [(0, "success", 0)])
    with sqlite3.connect(database) as connection:
        # DROP COLUMN refuses an indexed column: the upgrade fails after it has added tables and columns.
        connection.execute("CREATE INDEX ix_blocker ON evaluation_trials (grasp_attempts)")
    with pytest.raises(sqlalchemy.exc.OperationalError):
        command.upgrade(configuration, "a4c8e1f2b753")
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT version_num FROM alembic_version").fetchall() == [("e7a1c3d5f902",)]
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert not tables & {"evaluation_labels", "evaluation_trial_labels"}
        columns = {row[1] for row in connection.execute("PRAGMA table_info(evaluation_trials)")}
        assert "result" not in columns and "outcome" in columns
        connection.execute("DROP INDEX ix_blocker")
    command.upgrade(configuration, "a4c8e1f2b753")
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT result, attempt FROM evaluation_trials").fetchall() == [("success", 1)]


def test_case_variants_share_a_label_and_a_touch_survives_a_success(tmp_path: Path) -> None:
    outcomes = (
        '[{"name": "success", "success": true}, {"name": "Timeout"}, {"name": "timeout"}, '
        '{"name": "Wrong box"}, {"name": "wrong box"}]'
    )
    configuration, database = _legacy(
        tmp_path, outcomes, [(0, "success", 1), (1, "Timeout", 0), (2, "timeout", 0), (3, "wrong box", 0)]
    )
    command.upgrade(configuration, "a4c8e1f2b753")
    with sqlite3.connect(database) as connection:
        labels = dict(connection.execute("SELECT id, name FROM evaluation_labels").fetchall())
        assert sorted(labels.values()) == ["Human touch", "Timeout", "Wrong box"]
        links = connection.execute("SELECT position, label_id FROM evaluation_trial_labels").fetchall()
        assert sorted((position, labels[label_id]) for position, label_id in links) == [
            (0, "Human touch"),  # touched, and still a success
            (1, "Timeout"),
            (2, "Timeout"),
            (3, "Wrong box"),
        ]
        assert connection.execute("SELECT result FROM evaluation_trials ORDER BY position").fetchall() == [
            ("success",),
            ("fail",),
            ("fail",),
            ("fail",),
        ]


def test_downgrade_keeps_every_rate_even_with_a_label_named_success(tmp_path: Path) -> None:
    configuration, database = _legacy(
        tmp_path,
        '[{"name": "success", "success": true}, {"name": "dropped"}]',
        [(0, "success", 0), (1, "dropped", 0), (2, "success", 0), (3, None, 0)],
    )
    command.upgrade(configuration, "a4c8e1f2b753")
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        # An operator's label named Success (or Fail) on a failed trial, and a failed trial without labels.
        connection.execute(
            "INSERT INTO evaluation_labels (id, evaluation_id, position, name, name_key, color, key, builtin) "
            "VALUES ('l-success', 'e', 9, 'Success', 'success', 'green', NULL, NULL)"
        )
        connection.execute("DELETE FROM evaluation_trial_labels WHERE position = 1")
        connection.execute(
            "INSERT INTO evaluation_trial_labels (evaluation_id, position, label_id) VALUES ('e', 1, 'l-success')"
        )
        connection.execute("UPDATE evaluation_trials SET result = 'fail' WHERE position = 2")
    assert _rate(database, "result", "success") == (1, 3)

    command.downgrade(configuration, "e7a1c3d5f902")
    assert _rate(database, "outcome", "success") == (1, 3)
    with sqlite3.connect(database) as connection:
        outcomes = json.loads(connection.execute("SELECT outcomes FROM evaluations").fetchone()[0])
        assert [o["name"] for o in outcomes if o["success"]] == ["success"]
        names = [o["name"] for o in outcomes]
        assert len(names) == len(set(names))
        assert connection.execute("SELECT outcome FROM evaluation_trials ORDER BY position").fetchall() == [
            ("success",),
            ("fail",),
            ("fail",),
            (None,),
        ]


_TABLES = ("projects", "datasets", "models", "scene_sets", "evaluations", "evaluation_trials", "evaluation_labels")


def _counts(database: Path) -> dict[str, int]:
    with sqlite3.connect(database) as connection:
        return {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in _TABLES}


def test_v1_upgrade_keeps_every_prototype_row_and_makes_every_dataset_training(tmp_path: Path) -> None:
    scenes = '[{"id": "S1", "name": "Left", "prompt": "pick the red block"}]'
    configuration, database = _legacy(
        tmp_path, '[{"name": "success", "success": true}, {"name": "wrong box", "success": false}]', []
    )
    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO project_environments (id, project_id, name) VALUES ('env', 'p', 'Desk')")
        for dataset_id, name in (("d1", "Eval · Spots · 2026-12-04 10.43"), ("d2", "Demos"), ("d3", "link")):
            connection.execute(
                "INSERT INTO datasets (id, name, path, project_id, environment_id, default_task) "
                "VALUES (?, ?, ?, 'p', 'env', '')",
                (dataset_id, name, f"/data/{dataset_id}"),
            )
        connection.execute(
            "INSERT INTO models (id, name, path, policy, properties, dataset_id, project_id, version) "
            "VALUES ('m', 'pi05 SPS', '/models/m', 'pi05', '{}', 'd3', 'p', 1)"
        )
        connection.execute(
            f"INSERT INTO scene_sets (id, project_id, name, scenes) VALUES ('s', 'p', 'Spots', '{scenes}')"
        )
        connection.execute(f"UPDATE evaluations SET scene_set_id = 's', scenes = '{scenes}', dataset_id = 'd1'")
        connection.execute(
            "INSERT INTO evaluations (id, project_id, name, scenes, models, trials_per_scene, trial_order, outcomes, "
            "control, after_trial, operator, notes, status) "
            "VALUES ('orphan', 'p', 'Gone', '[]', '[]', 1, 'blocked', '[]', '{}', 'teleop', '', '', 'finished')"
        )
        for position, outcome, touch in ((0, "success", 0), (1, "wrong box", 1), (2, None, 0)):
            connection.execute(
                "INSERT INTO evaluation_trials (evaluation_id, position, model_id, scene_id, repeat, prompt, status, "
                "outcome, human_touch, notes) VALUES ('e', ?, 'm', 'S1', 0, 'pick', ?, ?, ?, '')",
                (position, "pending" if outcome is None else "scored", outcome, touch),
            )
    command.upgrade(configuration, "a4c8e1f2b753")
    before = _counts(database)

    command.upgrade(configuration, "head")
    assert _counts(database) == before
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT DISTINCT kind FROM datasets").fetchall() == [("training",)]
        assert connection.execute("SELECT COUNT(*) FROM datasets WHERE origin IS NOT NULL").fetchone() == (0,)
        rows = connection.execute(
            "SELECT id, scene_set_origin_id, scene_set_name, scenes, finished_early, draft_id FROM evaluations "
            "ORDER BY id"
        ).fetchall()
        assert [(row[0], row[1], row[2], row[4], row[5]) for row in rows] == [
            ("e", "s", "Spots", 0, None),
            ("orphan", None, "", 0, None),
        ]
        assert json.loads(rows[0][3]) == json.loads(scenes)  # the snapshot is untouched
        trials = connection.execute(
            "SELECT position, result, held_at, runtime, start_pose_offset FROM evaluation_trials ORDER BY position"
        ).fetchall()
        assert trials == [(0, "success", None, None, None), (1, "fail", None, None, None), (2, None, None, None, None)]
        assert connection.execute("SELECT base_confirmed_at FROM models").fetchall() == [(None,)]
        connection.execute("INSERT INTO evaluation_drafts (id, project_id, body) VALUES ('draft', 'p', '{}')")
        connection.execute("UPDATE evaluations SET draft_id = 'draft' WHERE id = 'e'")
        with pytest.raises(sqlite3.IntegrityError):  # one evaluation per draft: Start's idempotency key
            connection.execute("UPDATE evaluations SET draft_id = 'draft' WHERE id = 'orphan'")

    command.downgrade(configuration, "a4c8e1f2b753")
    assert _counts(database) == before
    with sqlite3.connect(database) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        columns = {row[1] for row in connection.execute("PRAGMA table_info(datasets)")}
    assert "evaluation_drafts" not in tables
    assert not columns & {"kind", "origin"}
    command.upgrade(configuration, "head")  # and up again
    assert _counts(database) == before


def test_draft_hash_is_backfilled_from_the_consumed_draft_and_dropped(tmp_path: Path) -> None:
    """Review r4 #6: an evaluation keeps the hash of the body it was started from."""
    from services.evaluation_drafts import body_hash

    settings = Settings(STORAGE_DIR=tmp_path, DATABASE_FILE="test.db")
    configuration = MigrationManager(settings).get_alembic_config()
    command.upgrade(configuration, "c9d3f1a7e254")
    database = settings.data_dir / settings.database_file
    body = {"models": [], "trials_per_scene": 2, "environment_id": "env"}
    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO projects (id, name) VALUES ('p', 'P')")
        for evaluation_id, draft_id in (("started", "d1"), ("plain", None)):
            connection.execute(
                "INSERT INTO evaluations (id, project_id, name, scenes, models, trials_per_scene, trial_order, "
                "control, after_trial, operator, notes, status, draft_id) "
                "VALUES (?, 'p', 'E', '[]', '[]', 1, 'blocked', '{}', 'hold', '', '', 'planned', ?)",
                (evaluation_id, draft_id),
            )
        connection.execute(
            "INSERT INTO evaluation_drafts (id, project_id, body, submitted_evaluation_id) VALUES ('d1', 'p', ?, ?)",
            (json.dumps(body), "started"),
        )
    command.upgrade(configuration, "head")
    with sqlite3.connect(database) as connection:
        hashes = dict(connection.execute("SELECT id, draft_hash FROM evaluations").fetchall())
    assert hashes == {"started": body_hash(body), "plain": None}
    command.downgrade(configuration, "c9d3f1a7e254")
    with sqlite3.connect(database) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(evaluations)")}
    assert "draft_hash" not in columns
