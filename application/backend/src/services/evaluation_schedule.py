"""The trial schedule of an evaluation, fixed when it is created.

Deterministic: the same scenes, models, trials per scene and order give the same schedule. Scenes run in the
scene set's order, each to the end before the next, so a scene is laid out once per model block, not per trial.

- ``blocked``: in each scene, all trials of one model, then all of the next. The model order reverses every other
  scene, so the model that ends a scene starts the next one: one model load fewer per scene, and no model always
  runs first (drift in light, battery heat or the operator's resets does not favour one model).
- ``same``: as ``blocked``, with the same model order in every scene.
- ``abba``: in each scene, rounds of one trial per model, the order reversed every other round
  (A B, B A, A B, ...): every model sees the scene early and late, at a model load per trial or so.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from schemas.evaluation import EvaluationTrial

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from schemas.evaluation import Scene, ScheduleOrder


def build_schedule(
    scenes: Sequence[Scene], model_ids: Sequence[UUID], trials_per_scene: int, order: ScheduleOrder
) -> list[EvaluationTrial]:
    """Every trial of the evaluation, indexed in the order they run."""
    if trials_per_scene < 1:
        raise ValueError("trials_per_scene must be at least 1")
    indexed_models = list(enumerate(model_ids))
    runs: list[tuple[Scene, int, UUID, int]] = []
    for scene_number, scene in enumerate(scenes):
        if order in {"blocked", "same"}:
            models = indexed_models if order == "same" or scene_number % 2 == 0 else list(reversed(indexed_models))
            runs += [(scene, slot, model, repeat) for slot, model in models for repeat in range(trials_per_scene)]
        elif order == "abba":
            for repeat in range(trials_per_scene):
                models = indexed_models if repeat % 2 == 0 else list(reversed(indexed_models))
                runs += [(scene, slot, model, repeat) for slot, model in models]
        else:
            raise ValueError(f"Unknown schedule order {order!r}")
    return [
        EvaluationTrial(
            index=index,
            model_id=model,
            model_slot=slot,
            scene_id=scene.id,
            repeat=repeat,
            prompt=scene.prompt,
        )
        for index, (scene, slot, model, repeat) in enumerate(runs)
    ]
