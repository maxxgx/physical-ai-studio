"""The frozen evaluation v1 API contract (build plan §2): every path and field the UI is built against.

A field change after the contract froze is a ``feat(api)!:`` commit; change this test with it.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.openapi.utils import get_openapi

from main import app


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    return get_openapi(title=app.title, version=app.version, routes=app.routes)


def _schema(spec: dict[str, Any], name: str) -> dict[str, Any]:
    schemas = spec["components"]["schemas"]
    assert name in schemas, f"{name} is not in the OpenAPI schemas"
    return schemas[name]


def _props(spec: dict[str, Any], name: str) -> dict[str, Any]:
    return _schema(spec, name)["properties"]


def _enum(prop: dict[str, Any]) -> set[str]:
    """The values of a Literal property, nullable or not."""
    if "enum" in prop:
        return set(prop["enum"])
    if "const" in prop:
        return {prop["const"]}
    values: set[str] = set()
    for option in prop.get("anyOf", []):
        values |= _enum(option) if option.get("type") != "null" else set()
    return values


def _ref(prop: dict[str, Any]) -> str | None:
    """The schema a property refers to, nullable or not."""
    if "$ref" in prop:
        return prop["$ref"].rsplit("/", 1)[-1]
    for option in prop.get("anyOf", []):
        if "$ref" in option:
            return option["$ref"].rsplit("/", 1)[-1]
    return None


PATHS = {
    ("get", "/api/projects/{project_id}/evaluation-recordings"),
    ("put", "/api/projects/{project_id}/evaluation-drafts/{draft_id}"),
    ("get", "/api/projects/{project_id}/evaluation-drafts/{draft_id}"),
    ("post", "/api/projects/{project_id}/evaluation-drafts/{draft_id}/start"),
    ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/run-again"),
    ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/prepare"),
    ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/start"),
    ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/result"),
    ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/abort"),
    ("patch", "/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}"),
    ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/models/{model_id}/skip"),
    ("patch", "/api/projects/{project_id}/evaluations/{evaluation_id}"),
    ("delete", "/api/projects/{project_id}/evaluations/{evaluation_id}"),
    ("get", "/api/projects/{project_id}/evaluations/{evaluation_id}/results"),
    ("post", "/api/runtime/sessions/{session_id}/end"),
    ("get", "/api/projects/{project_id}/models/lineage"),
    ("put", "/api/models/{model_id}/base"),
    ("put", "/api/models/{model_id}/parent"),
    ("post", "/api/dataset"),
    ("delete", "/api/dataset/{dataset_id}"),
}


@pytest.mark.parametrize(("method", "path"), sorted(PATHS))
def test_every_path_of_the_contract_is_served(spec, method, path) -> None:
    assert method in spec["paths"].get(path, {}), f"{method.upper()} {path}"


def _response_schema(spec: dict[str, Any], method: str, path: str, code: str = "200") -> str | None:
    content = spec["paths"][path][method]["responses"][code].get("content", {})
    schema = content.get("application/json", {}).get("schema", {})
    if schema.get("type") == "array":
        schema = schema["items"]
    return _ref(schema)


@pytest.mark.parametrize(
    ("method", "path", "code", "schema"),
    [
        ("get", "/api/projects/{project_id}/evaluation-recordings", "200", "EvaluationRecording"),
        ("put", "/api/projects/{project_id}/evaluation-drafts/{draft_id}", "200", "EvaluationDraft"),
        ("post", "/api/projects/{project_id}/evaluation-drafts/{draft_id}/start", "201", "Evaluation"),
        ("post", "/api/projects/{project_id}/evaluation-drafts/{draft_id}/start", "200", "Evaluation"),
        ("post", "/api/projects/{project_id}/evaluation-drafts/{draft_id}/start", "400", "StartRefused"),
        ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/run-again", "201", "RunAgainDraft"),
        (
            "post",
            "/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/prepare",
            "200",
            "PreparedTrial",
        ),
        (
            "post",
            "/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/start",
            "200",
            "EvaluationTrial",
        ),
        ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/start", "409", "StartFailed"),
        ("post", "/api/projects/{project_id}/evaluations/{evaluation_id}/models/{model_id}/skip", "200", "Evaluation"),
        ("post", "/api/runtime/sessions/{session_id}/end", "200", "SessionEnded"),
        ("get", "/api/projects/{project_id}/models/lineage", "200", "ModelLineage"),
        ("put", "/api/models/{model_id}/base", "200", "LineageNode"),
    ],
)
def test_responses_have_the_contract_schemas(spec, method, path, code, schema) -> None:
    assert _response_schema(spec, method, path, code) == schema


def test_dataset_kind_origin_and_read_only(spec) -> None:
    dataset = _props(spec, "Dataset-Output")  # Dataset-Input is what POST /api/dataset takes
    assert _enum(dataset["kind"]) == {"training", "evaluation", "model_link"}
    assert _ref(dataset["origin"]) == "DatasetOrigin"
    assert dataset["read_only"]["type"] == "boolean"
    assert "read_only" in _schema(spec, "Dataset-Output")["required"]
    created = _props(spec, "Dataset-Input")  # what POST /api/dataset takes: read_only is output only
    assert "read_only" not in created
    assert {"kind", "origin"} <= set(created)
    assert set(_props(spec, "DatasetOrigin")) == {
        "evaluation_id",
        "evaluation_started_at",
        "scene_set_id",
        "scene_set_name",
        "evaluation_deleted",
    }
    recording = _props(spec, "EvaluationRecording")
    assert set(recording) == {"dataset", "episodes", "size_bytes", "status", "evaluation_id"}
    assert _enum(recording["status"]) == {"linked", "unlinked", "from_deleted"}


def test_drafts(spec) -> None:
    body = _props(spec, "EvaluationDraftBody")
    assert set(body) == {
        "models",
        "device",
        "scenes",
        "environment_id",
        "trials_per_scene",
        "order",
        "time_limit_s",
        "labels",
        "control",
        "multi_eval",
        "clone_of",
        "notes",
    }
    assert set(_props(spec, "MultiEvalConfig")) == {"target_count", "scene_counts"}
    assert _enum(body["order"]) == {"blocked", "same", "abba"}
    assert set(_props(spec, "DraftModel")) == {"model_id", "backend", "variant", "device", "color", "execution"}
    assert _enum(_props(spec, "SceneSetSource")["source"]) == {"set"}
    assert _enum(_props(spec, "SnapshotSource")["source"]) == {"snapshot"}
    assert set(_props(spec, "EvaluationControl")) == {"hz", "execution", "grace_s"}
    assert set(_props(spec, "EvaluationDraft")) == {
        "id",
        "project_id",
        "body",
        "submitted_evaluation_id",
        "body_hash",
        "problems",
        "created_at",
        "updated_at",
    }
    assert set(_props(spec, "DraftProblem")) == {"field", "code", "message"}
    assert "body_hash" in _props(spec, "EvaluationDraft")  # r2 #12: Start names the body it saw
    assert set(_props(spec, "DraftStart")) == {"body_hash"}
    assert {"no_models", "too_many_models", "no_scenes", "no_environment", "model_export_missing"} <= _enum(
        _props(spec, "DraftProblem")["code"]
    )
    assert set(_props(spec, "RunAgainDraft")) >= {"scene_set", "body", "id"}
    assert set(_props(spec, "SceneSetChange")) == {"changed", "as_run", "now"}


def test_evaluation_summary_and_live_trial(spec) -> None:
    summary = _props(spec, "EvaluationSummary")
    assert {
        "draft_id",
        "clone_of",
        "scene_set_origin_id",
        "scene_set_name",
        "finished_early",
        "model_scores",
        "multi_eval",
    } <= set(summary)
    assert set(_props(spec, "ModelScore")) == {
        "model_id",
        "slot",
        "successes",
        "n",
        "planned",
        "skipped",
        "items_succeeded",
        "items_total",
    }
    assert _ref(_props(spec, "Evaluation")["live"]) == "LiveTrial"
    live = _props(spec, "LiveTrial")
    assert set(live) == {
        "index",
        "attempt",
        "session_id",
        "phase",
        "since",
        "control_acked_at",
        "held_at",
        "stop_reason",
    }
    assert _enum(live["phase"]) == {"preparing", "starting", "running", "stopping", "saving"}
    assert _enum(live["stop_reason"]) == {"success", "fail", "abort", "time_limit"}


def test_trial_fields(spec) -> None:
    trial = _props(spec, "EvaluationTrial")
    assert "skipped" in _enum(trial["status"])
    assert {"start_pose_offset", "runtime", "held_at", "editable", "item_outcomes"} <= set(trial)
    assert _ref(trial["start_pose_offset"]) == "PoseOffset"
    assert set(_props(spec, "PoseOffset")) == {"unit", "max", "worst", "joints"}
    assert set(_props(spec, "TrialRuntime")) == {"backend", "variant", "device_requested", "device_resolved"}
    # r2: a client-made Start request id and the Prepare's token (review r2 #1, #11).
    assert set(_props(spec, "TrialStart")) == {"session_id", "attempt", "request_id", "prepare_token"}
    assert set(_schema(spec, "TrialStart")["required"]) == {"session_id", "request_id", "prepare_token"}
    assert set(_props(spec, "TrialAttempt")) == {"attempt", "request_id", "session_id"}
    assert set(_props(spec, "TrialPrepare")) == {"session_id"}
    assert set(_props(spec, "PreparedTrial")) == {"trial", "model", "prepare_token"}
    assert _enum(_props(spec, "StartFailed")["half"]) == {"episode", "control"}


def test_results(spec) -> None:
    assert {"trained_on_set", "skipped", "not_run"} <= set(_props(spec, "ModelResult"))
    assert "skipped" in _props(spec, "ModelSceneResult")


def test_delete_evaluation_takes_recordings_keep_or_delete(spec) -> None:
    operation = spec["paths"]["/api/projects/{project_id}/evaluations/{evaluation_id}"]["delete"]
    (recordings,) = [param for param in operation["parameters"] if param["name"] == "recordings"]
    assert _enum(recordings["schema"]) == {"keep", "delete"}
    assert recordings["schema"]["default"] == "keep"


def test_scene_name_is_optional_and_a_capture_can_skip_the_photo(spec) -> None:
    scene = _schema(spec, "Scene")
    assert "name" not in scene.get("required", [])
    assert scene["properties"]["name"].get("minLength", 0) == 0
    assert _props(spec, "CapturePhoto")["photo"]["default"] is True
    photo = _props(spec, "CapturedPhoto")["photo"]
    assert {option.get("type") for option in photo["anyOf"]} >= {"null"}


def test_session_joints_takeover_and_resolved_device(spec) -> None:
    environment = _props(spec, "SessionEnvironment")
    assert _ref(environment["joints"]["items"]) == "SessionJoint"
    joint = _props(spec, "SessionJoint")
    assert set(joint) == {"name", "unit", "role"}
    assert _enum(joint["unit"]) == {"deg", "rad", "m", "normalized", "unknown"}
    assert _enum(joint["role"]) == {"arm", "gripper"}
    assert "resolved_device" in _props(spec, "SessionModel")
    assert _ref(_props(spec, "SessionState")["takeover"]) == "TakeoverState"
    assert set(_props(spec, "TakeoverState")) == {"within_deg", "since"}


def test_observation_and_alignment_shape(spec) -> None:
    observation = _props(spec, "ObservationMessage")
    assert {"state_age_s", "leader", "leader_age_s", "alignment"} <= set(observation)
    assert _ref(observation["alignment"]) == "Alignment"
    alignment = _props(spec, "Alignment")
    assert set(alignment) == {"fresh", "comparable", "unit", "max_arm", "joints"}
    joint = _props(spec, "AlignmentJoint")
    assert set(joint) == {"name", "role", "delta", "move", "within"}
    assert _enum(joint["move"]) == {"+", "-"}


def test_takeover_commands_are_client_commands(spec) -> None:
    take = _props(spec, "TakeOverWhenAlignedCommand")
    assert _enum(take["command"]) == {"take_over_when_aligned"}
    assert take["within_deg"]["default"] == 3
    assert take["within_deg"]["maximum"] == 3  # the server never engages wider (review #12)
    assert _enum(_props(spec, "CancelTakeoverCommand")["command"]) == {"cancel_takeover"}
    # One operation for leaving between trials: disarm, unload any control, hold with a receipt (r2 #7).
    assert _enum(_props(spec, "ReleaseAndHoldCommand")["command"]) == {"release_and_hold"}
    assert "evaluation_id" in _props(spec, "LoadDatasetCommand")


def test_lineage(spec) -> None:
    lineage = _props(spec, "ModelLineage")
    assert set(lineage) == {"scene_sets", "selected_scene_set", "bases", "nodes"}
    assert set(_props(spec, "LineageSceneSet")) == {"key", "name", "evaluations", "latest_at"}
    assert set(_props(spec, "LineageBase")) == {"id", "name", "policy"}
    node = _props(spec, "LineageNode")
    assert {"ancestry", "score", "parent_model_id"} <= set(node)
    assert _enum(_props(spec, "ParentAncestry")["kind"]) == {"parent"}
    assert set(_props(spec, "BaseAncestry")) == {"kind", "base_id", "confirmed", "confirmed_at"}
    assert _enum(_props(spec, "UnknownAncestry")["kind"]) == {"unknown"}
    assert set(_props(spec, "LineageScore")) == {
        "evaluation_id",
        "evaluation_at",
        "finished",
        "finished_early",
        "successes",
        "n",
        "planned",
        "trained_on_set",
    }
    operation = spec["paths"]["/api/projects/{project_id}/models/lineage"]["get"]
    assert [param["name"] for param in operation["parameters"] if param["in"] == "query"] == ["scene_set"]
    assert set(_props(spec, "ModelBaseUpdate")) == {"confirmed"}


def test_session_end(spec) -> None:
    assert set(_props(spec, "SessionEnded")) == {"ended_at"}
    assert "504" in spec["paths"]["/api/runtime/sessions/{session_id}/end"]["post"]["responses"]
