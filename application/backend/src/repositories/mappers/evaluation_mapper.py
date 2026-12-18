from db.schema import EvaluationDB, EvaluationLabelDB, EvaluationTrialDB, SceneSetDB
from repositories.mappers.base_mapper_interface import IBaseMapper
from schemas.evaluation import Evaluation, EvaluationLabel, EvaluationTrial, SceneSet, normal_label_name

_ANNOTATIONS = {"index", "label_ids", "notes", "vibe_score", "item_outcomes", "editable"}
"""Trial fields not in its own columns (``label_ids``), written only with the labels (``notes``, ``vibe_score``,
``item_outcomes``), or worked out on read (``editable``)."""

_TRIAL_JSON = {"start_pose_offset", "runtime"}
"""Trial fields stored as JSON."""


class SceneSetMapper(IBaseMapper):
    @staticmethod
    def to_schema(db_schema: SceneSet) -> SceneSetDB:
        return SceneSetDB(
            id=str(db_schema.id),
            project_id=str(db_schema.project_id),
            name=db_schema.name,
            scenes=[scene.model_dump(mode="json") for scene in db_schema.scenes],
            created_at=db_schema.created_at,
            updated_at=db_schema.updated_at,
        )

    @staticmethod
    def from_schema(model: SceneSetDB) -> SceneSet:
        return SceneSet.model_validate(
            {
                "id": model.id,
                "project_id": model.project_id,
                "name": model.name,
                "scenes": model.scenes,
                "created_at": model.created_at,
                "updated_at": model.updated_at,
            }
        )


class EvaluationTrialMapper(IBaseMapper):
    @staticmethod
    def to_schema(db_schema: EvaluationTrial) -> EvaluationTrialDB:
        """The trial's own columns; its labels are linked separately (``EvaluationRepository.set_annotations``)."""
        fields = db_schema.model_dump(mode="python", exclude=_ANNOTATIONS | _TRIAL_JSON)
        fields.update(db_schema.model_dump(mode="json", include=_TRIAL_JSON))
        fields["model_id"] = str(db_schema.model_id)
        return EvaluationTrialDB(
            position=db_schema.index,
            notes=db_schema.notes,
            vibe_score=db_schema.vibe_score,
            item_outcomes=list(db_schema.item_outcomes) if db_schema.item_outcomes is not None else None,
            **fields,
        )

    @staticmethod
    def from_schema(model: EvaluationTrialDB, label_order: dict[str, int] | None = None) -> EvaluationTrial:
        fields = {name: getattr(model, name) for name in EvaluationTrial.model_fields if name not in _ANNOTATIONS}
        order = label_order or {}
        label_ids = sorted((link.label_id for link in model.label_links), key=lambda i: (order.get(i, len(order)), i))
        return EvaluationTrial.model_validate(
            {
                "index": model.position,
                "notes": model.notes,
                "vibe_score": model.vibe_score,
                "item_outcomes": model.item_outcomes,
                "label_ids": label_ids,
                **fields,
            }
        )


class EvaluationLabelMapper(IBaseMapper):
    @staticmethod
    def to_schema(db_schema: EvaluationLabel, evaluation_id: str = "", position: int = 0) -> EvaluationLabelDB:
        return EvaluationLabelDB(
            id=str(db_schema.id),
            evaluation_id=evaluation_id,
            position=position,
            name=db_schema.name,
            name_key=normal_label_name(db_schema.name),
            color=db_schema.color,
            key=db_schema.key,
            builtin=db_schema.builtin,
        )

    @staticmethod
    def from_schema(model: EvaluationLabelDB) -> EvaluationLabel:
        return EvaluationLabel.model_validate(
            {"id": model.id, "name": model.name, "color": model.color, "key": model.key, "builtin": model.builtin}
        )


class EvaluationMapper(IBaseMapper):
    @staticmethod
    def to_schema(db_schema: Evaluation) -> EvaluationDB:
        data = db_schema.model_dump(mode="json")
        return EvaluationDB(
            id=str(db_schema.id),
            project_id=str(db_schema.project_id),
            name=db_schema.name,
            scene_set_id=data["scene_set_id"],
            scenes=data["scenes"],
            models=data["models"],
            trials_per_scene=db_schema.trials_per_scene,
            trial_order=db_schema.order,
            time_limit_s=db_schema.time_limit_s,
            control=data["control"],
            multi_eval=data["multi_eval"],
            after_trial=db_schema.after_trial,
            environment_id=data["environment_id"],
            dataset_id=data["dataset_id"],
            operator=db_schema.operator,
            notes=db_schema.notes,
            status=db_schema.status,
            created_at=db_schema.created_at,
            started_at=db_schema.started_at,
            finished_at=db_schema.finished_at,
            draft_id=data["draft_id"],
            clone_of=data["clone_of"],
            scene_set_origin_id=db_schema.scene_set_origin_id,
            scene_set_name=db_schema.scene_set_name,
            finished_early=db_schema.finished_early,
            labels=[
                EvaluationLabelMapper.to_schema(label, str(db_schema.id), position)
                for position, label in enumerate(db_schema.labels)
            ],
            trials=[EvaluationTrialMapper.to_schema(trial) for trial in db_schema.trials],
        )

    @staticmethod
    def from_schema(model: EvaluationDB) -> Evaluation:
        label_order = {label.id: position for position, label in enumerate(model.labels)}
        return Evaluation.model_validate(
            {
                "id": model.id,
                "project_id": model.project_id,
                "name": model.name,
                "scene_set_id": model.scene_set_id,
                "scenes": model.scenes,
                "models": model.models,
                "trials_per_scene": model.trials_per_scene,
                "order": model.trial_order,
                "time_limit_s": model.time_limit_s,
                "labels": [EvaluationLabelMapper.from_schema(label) for label in model.labels],
                "control": model.control,
                "multi_eval": model.multi_eval,
                "after_trial": model.after_trial,
                "environment_id": model.environment_id,
                "dataset_id": model.dataset_id,
                "operator": model.operator,
                "notes": model.notes,
                "status": model.status,
                "created_at": model.created_at,
                "started_at": model.started_at,
                "finished_at": model.finished_at,
                "draft_id": model.draft_id,
                "clone_of": model.clone_of,
                "scene_set_origin_id": model.scene_set_origin_id,
                "scene_set_name": model.scene_set_name,
                "finished_early": model.finished_early,
                "trials": [EvaluationTrialMapper.from_schema(trial, label_order) for trial in model.trials],
            }
        )
