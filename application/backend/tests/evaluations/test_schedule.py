from itertools import pairwise
from uuid import uuid4

import pytest

from schemas.evaluation import Scene
from services.evaluation_schedule import build_schedule

A, B, C = uuid4(), uuid4(), uuid4()
NAMES = {A: "A", B: "B", C: "C"}
SCENES = [Scene(id=f"S{n}", name=f"Spot {n}", prompt=f"put the battery in box {n}") for n in (1, 2, 3)]


def _runs(trials) -> list[str]:
    return [f"{trial.scene_id}{NAMES[trial.model_id]}" for trial in trials]


def test_blocked_runs_each_model_through_a_scene_and_reverses_the_order_every_other_scene() -> None:
    trials = build_schedule(SCENES, [A, B], 2, "blocked")
    assert _runs(trials) == ["S1A", "S1A", "S1B", "S1B", "S2B", "S2B", "S2A", "S2A", "S3A", "S3A", "S3B", "S3B"]
    assert [trial.index for trial in trials] == list(range(12))
    assert [trial.repeat for trial in trials[:4]] == [0, 1, 0, 1]
    # The model ending a scene starts the next: one switch per scene, not one per model block (5 here).
    switches = sum(1 for before, after in pairwise(trials) if before.model_id != after.model_id)
    assert switches == 3


def test_abba_alternates_the_model_order_by_round_within_each_scene() -> None:
    trials = build_schedule(SCENES[:2], [A, B], 3, "abba")
    assert _runs(trials) == ["S1A", "S1B", "S1B", "S1A", "S1A", "S1B", "S2A", "S2B", "S2B", "S2A", "S2A", "S2B"]
    assert [trial.repeat for trial in trials[:6]] == [0, 0, 1, 1, 2, 2]


def test_abba_with_three_models_reverses_whole_rounds() -> None:
    assert _runs(build_schedule(SCENES[:1], [A, B, C], 2, "abba")) == ["S1A", "S1B", "S1C", "S1C", "S1B", "S1A"]


def test_every_model_gets_the_same_trials_on_every_scene_and_the_scene_prompt() -> None:
    for order in ("blocked", "abba"):
        trials = build_schedule(SCENES, [A, B, C], 4, order)
        assert len(trials) == 3 * 3 * 4
        for scene in SCENES:
            for model in (A, B, C):
                mine = [t for t in trials if t.scene_id == scene.id and t.model_id == model]
                assert sorted(t.repeat for t in mine) == [0, 1, 2, 3]
                assert {t.prompt for t in mine} == {scene.prompt}
        assert all(trial.status == "pending" and trial.result is None and trial.label_ids == [] for trial in trials)


def test_the_schedule_is_deterministic() -> None:
    assert build_schedule(SCENES, [A, B], 3, "abba") == build_schedule(SCENES, [A, B], 3, "abba")


def test_a_single_model_just_repeats() -> None:
    assert _runs(build_schedule(SCENES[:1], [A], 3, "abba")) == ["S1A"] * 3


def test_at_least_one_trial_per_scene() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        build_schedule(SCENES, [A], 0, "blocked")
