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
