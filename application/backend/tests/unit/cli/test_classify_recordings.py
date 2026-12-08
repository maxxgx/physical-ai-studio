"""``datasets classify-recordings``: old evaluation datasets become recordings on verified ids; nothing deleted."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pytest
from click.testing import CliRunner
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from cli import cli
from db.migration import MigrationManager
from settings import Settings

PROJECT = "11111111-1111-1111-1111-111111111111"
OWNED, ORPHAN, LINK, FULL_LINK, DEMOS, USED_NAME = (str(uuid4()) for _ in range(6))
EVALUATION = "e0000000-0000-0000-0000-000000000001"


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    settings = Settings(STORAGE_DIR=tmp_path / "db", DATABASE_FILE="test.db")
    command.upgrade(MigrationManager(settings).get_alembic_config(), "head")
    path = settings.data_dir / settings.database_file
    roots = tmp_path / "datasets"

    def dataset(connection: sqlite3.Connection, dataset_id: str, name: str, episodes: int) -> None:
        root = roots / dataset_id
        if episodes:
            (root / "meta").mkdir(parents=True)
            (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": episodes}))
            (root / "videos.mp4").write_bytes(b"v" * (episodes * 100))
        connection.execute(
            "INSERT INTO datasets (id, name, path, project_id, environment_id, default_task) "
            "VALUES (?, ?, ?, ?, 'env', '')",
            (dataset_id, name, str(root), PROJECT),
        )

    with sqlite3.connect(path) as connection:
        connection.execute(f"INSERT INTO projects (id, name) VALUES ('{PROJECT}', 'Bucket')")
        connection.execute(f"INSERT INTO project_environments (id, project_id, name) VALUES ('env', '{PROJECT}', 'D')")
        dataset(connection, OWNED, "Eval · Spots · 2026-12-04 10.43", 3)
        dataset(connection, ORPHAN, "Eval · Spots · 2026-12-04 10.20", 12)  # a Start that never became one
        dataset(connection, LINK, "bucket sort sim (model link)", 0)
        dataset(connection, FULL_LINK, "Imported", 5)
        dataset(connection, DEMOS, "Demos", 4)
        dataset(connection, USED_NAME, "Eval · Spots · 2026-12-03 09.00", 2)
        connection.execute(
            "INSERT INTO evaluations (id, project_id, name, scenes, models, trials_per_scene, trial_order, control, "
            "after_trial, dataset_id, operator, notes, status, scene_set_origin_id, scene_set_name, created_at) "
            f"VALUES ('{EVALUATION}', '{PROJECT}', 'Friday', '[]', '[]', 1, 'blocked', '{{}}', 'teleop', '{OWNED}', "
            "'', '', 'finished', 'set-1', 'Spots', '2026-12-04 10:43:00')"
        )
        for model_id, dataset_id in (("m1", LINK), ("m2", FULL_LINK), ("m3", USED_NAME)):
            connection.execute(
                "INSERT INTO models (id, name, path, policy, properties, dataset_id, project_id, version) "
                f"VALUES ('{model_id}', '{model_id}', '/m', 'pi05', '{{}}', '{dataset_id}', '{PROJECT}', 1)"
            )

    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    @asynccontextmanager
    async def session_context():
        async with sessions() as session:
            yield session

    monkeypatch.setattr("db.get_async_db_session_ctx", session_context)
    return path


def _run(*args: str):
    return CliRunner().invoke(cli, ["datasets", "classify-recordings", "--project-id", PROJECT, *args])


def _kinds(database: Path) -> dict[str, tuple[str, dict | None]]:
    with sqlite3.connect(database) as connection:
        rows = connection.execute("SELECT id, kind, origin FROM datasets").fetchall()
    return {row[0]: (row[1], json.loads(row[2]) if row[2] else None) for row in rows}


def _footprint(database: Path) -> tuple[dict[str, int], int]:
    tables = ("datasets", "models", "evaluations", "projects")
    with sqlite3.connect(database) as connection:
        counts = {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in tables}
    root = database.parent.parent.parent / "datasets"
    size = sum((Path(folder) / name).stat().st_size for folder, _dirs, files in os.walk(root) for name in files)
    return counts, size


def test_the_plan_names_rule_facts_episodes_and_size_and_writes_nothing(database: Path) -> None:
    before = _kinds(database)
    result = _run()
    assert result.exit_code == 0, result.output
    lines = {line.split()[0]: line for line in result.output.splitlines() if line[:8] in {i[:8] for i in before}}
    assert "rule 1  training -> evaluation" in lines[OWNED]
    assert f"owner={EVALUATION}" in lines[OWNED]
    assert "rule 2  training -> evaluation" in lines[ORPHAN] and "episodes=12" in lines[ORPHAN]
    assert "rule 3  training -> model_link" in lines[LINK]
    assert "rule 4  training (no change)" in lines[FULL_LINK]  # a model's dataset with episodes: training data
    assert "rule 4" in lines[DEMOS]
    assert "rule 4" in lines[USED_NAME]  # Studio-named, but a model uses it
    assert "size=1.2 KB" in lines[ORPHAN]
    assert "evaluations=1 models=0 snapshots=0 studio_name=yes" in lines[OWNED]
    assert _kinds(database) == before


def test_apply_needs_ids_and_refuses_ids_outside_the_plan_or_without_a_change(database: Path) -> None:
    before = _kinds(database)
    for args in (
        ("--apply",),
        ("--apply", "--ids", f"{OWNED},{uuid4()}"),  # one id the plan does not have refuses the run
        ("--apply", "--ids", f"{ORPHAN},{DEMOS}"),  # a rule-4 id: its rule does not match
        ("--apply", "--ids", USED_NAME),
    ):
        result = _run(*args)
        assert result.exit_code == 2, (args, result.output)
        assert "nothing was written" in result.output.lower() or "nothing written" in result.output.lower()
        assert _kinds(database) == before, args


def test_verified_ids_are_classified_idempotently_and_nothing_is_deleted(database: Path) -> None:
    before = _footprint(database)
    result = _run("--apply", "--ids", f"{OWNED},{ORPHAN},{LINK}")
    assert result.exit_code == 0, result.output
    kinds = _kinds(database)
    assert kinds[OWNED][0] == "evaluation"
    assert kinds[OWNED][1] == {
        "evaluation_id": EVALUATION,
        "evaluation_started_at": "2026-12-04T10:43:00Z",
        "scene_set_id": "set-1",
        "scene_set_name": "Spots",
        "evaluation_deleted": False,
    }
    assert kinds[ORPHAN] == ("evaluation", None)  # 12 episodes, unlinked: rule 2 ignores emptiness
    assert kinds[LINK] == ("model_link", None)
    assert {kinds[i][0] for i in (FULL_LINK, DEMOS, USED_NAME)} == {"training"}
    assert _footprint(database) == before

    again = _run("--apply", "--ids", f"{OWNED},{ORPHAN},{LINK}")
    assert again.exit_code == 0, again.output
    assert _kinds(database) == kinds
    assert _footprint(database) == before
    plan = _run()
    assert all("(no change)" in line for line in plan.output.splitlines() if " rule " in line)


def test_a_kept_recording_keeps_its_deleted_owner_on_a_rerun(database: Path) -> None:
    """Review #14: after Delete → Keep, a Studio-named recording matches rule 2 again; it must keep its tombstone."""
    kept = str(uuid4())
    tombstone = {
        "evaluation_id": "e0000000-0000-0000-0000-00000000dead",
        "evaluation_started_at": "2026-12-07T21:00:00Z",
        "scene_set_id": "set-1",
        "scene_set_name": "Spots",
        "evaluation_deleted": True,
    }
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO datasets (id, name, path, project_id, environment_id, default_task, kind, origin) "
            "VALUES (?, 'Eval · Spots · 2026-12-07 21.00', '/nowhere', ?, 'env', '', 'evaluation', ?)",
            (kept, PROJECT, json.dumps(tombstone)),
        )
    plan = _run()
    (line,) = [line for line in plan.output.splitlines() if line.startswith(kept)]
    assert "rule 4  evaluation (no change)" in line and "already evaluation" in line
    applied = _run("--apply", "--ids", f"{kept},{ORPHAN}")
    assert applied.exit_code == 0, applied.output
    kinds = _kinds(database)
    assert kinds[kept] == ("evaluation", tombstone)  # never reset to an unlinked orphan
    assert kinds[ORPHAN] == ("evaluation", None)
