import sqlite3
from pathlib import Path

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
