// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import {
    SchemaEvaluation,
    SchemaEvaluationLabel,
    SchemaEvaluationSummary,
    SchemaEvaluationTrial,
    SchemaLiveTrial,
    SchemaModelResult,
    SchemaModelSceneResult,
    SchemaModelScore,
    SchemaPoseOffset,
    SchemaScene,
    SchemaSceneSet,
} from '../../api/openapi-spec';

export const getMockedScene = (overrides: Partial<SchemaScene> = {}): SchemaScene => ({
    id: 's1',
    name: 'S1 · battery',
    prompt: 'Put the battery in the blue box',
    objects: ['Battery', 'Blue box'],
    photo: null,
    ...overrides,
});

export const getMockedSceneSet = (overrides: Partial<SchemaSceneSet> = {}): SchemaSceneSet => ({
    id: 'set-1',
    project_id: 'project-1',
    name: 'Bucket sort',
    scenes: [getMockedScene()],
    ...overrides,
});

export const getMockedEvaluationTrial = (overrides: Partial<SchemaEvaluationTrial> = {}): SchemaEvaluationTrial => ({
    index: 0,
    model_id: 'model-a',
    scene_id: 's1',
    repeat: 0,
    prompt: 'Put the battery in the blue box',
    status: 'pending',
    result: null,
    label_ids: [],
    notes: '',
    aborts: 0,
    attempt: 0,
    revision: 0,
    episode_index: null,
    ended_by: null,
    error: null,
    started_at: null,
    ended_at: null,
    runtime: null,
    held_at: null,
    editable: false,
    start_pose_offset: null,
    ...overrides,
});

/** A trial between its Start and its saved result, as ``Evaluation.live`` gives it. */
export const getMockedLiveTrial = (overrides: Partial<SchemaLiveTrial> = {}): SchemaLiveTrial => ({
    index: 0,
    attempt: 1,
    session_id: 'session-1',
    phase: 'running',
    since: '2026-12-08T09:14:00Z',
    control_acked_at: '2026-12-08T09:14:00Z',
    held_at: null,
    stop_reason: null,
    ...overrides,
});

/** How far the arm started from the scene's saved pose (arm joints only), as the server measured it at Start. */
export const getMockedPoseOffset = (overrides: Partial<SchemaPoseOffset> = {}): SchemaPoseOffset => ({
    unit: 'deg',
    max: 6,
    worst: 'shoulder_lift',
    joints: { shoulder_pan: 2, shoulder_lift: 6, elbow_flex: 1, wrist_flex: 0.5, wrist_yaw: 0, wrist_roll: 0 },
    ...overrides,
});

/** Slip (key D), Regrasp (no key) and the Timeout every evaluation has. */
export const MOCK_LABELS: SchemaEvaluationLabel[] = [
    { id: 'label-slip', name: 'Slip', color: 'blue', key: 'd', builtin: null },
    { id: 'label-regrasp', name: 'Regrasp', color: 'orange', key: null, builtin: null },
    { id: 'label-timeout', name: 'Timeout', color: 'gray', key: null, builtin: 'timeout' },
];

/** An evaluation whose counts and current / next trial follow its trials, as the backend computes them. */
export const getMockedEvaluation = (overrides: Partial<SchemaEvaluation> = {}): SchemaEvaluation => {
    const trials = overrides.trials ?? [
        getMockedEvaluationTrial({ index: 0, model_id: 'model-a' }),
        getMockedEvaluationTrial({ index: 1, model_id: 'model-a' }),
    ];
    const current =
        trials.find((trial) => trial.status === 'running')?.index ??
        trials.find((trial) => trial.status === 'stopped')?.index ??
        null;
    const models = overrides.models ?? [
        { model_id: 'model-a', backend: 'openvino', device: 'auto', variant: 'original', name: 'F2' },
        { model_id: 'model-b', backend: 'openvino', device: 'auto', variant: 'original', name: 'H2' },
    ];
    return {
        id: 'evaluation-1',
        project_id: 'project-1',
        name: 'Bucket sort · today',
        scene_set_id: 'set-1',
        scenes: [getMockedScene()],
        models,
        trials_per_scene: 1,
        order: 'blocked',
        time_limit_s: 60,
        labels: MOCK_LABELS,
        control: { hz: 30, execution: { mode: 'sync', request_threshold: 0.5 }, grace_s: 3 },
        after_trial: 'teleop',
        environment_id: 'environment-1',
        dataset_id: 'dataset-eval',
        operator: '',
        notes: '',
        status: 'running',
        live: null,
        draft_id: null,
        clone_of: null,
        scene_set_origin_id: 'set-1',
        scene_set_name: 'Bucket sort',
        finished_early: false,
        created_at: '2026-12-08T09:14:00Z',
        started_at: '2026-12-08T09:14:00Z',
        ...overrides,
        model_scores: overrides.model_scores ?? modelScores(models, trials),
        trials,
        n_trials: trials.length,
        n_scored: trials.filter((trial) => trial.status === 'scored').length,
        current_trial: current,
        next_trial: trials.find((trial) => trial.status === 'pending')?.index ?? null,
    };
};

/** Each model's score in pick order, from the trials, as the backend sums them. */
export const modelScores = (models: { model_id: string }[], trials: SchemaEvaluationTrial[]): SchemaModelScore[] =>
    models.map(({ model_id }, slot) => {
        const own = trials.filter((trial) => trial.model_id === model_id);
        const scored = own.filter((trial) => trial.status === 'scored');
        return {
            model_id,
            slot,
            successes: scored.filter((trial) => trial.result === 'success').length,
            n: scored.length,
            planned: own.length,
            skipped: own.filter((trial) => trial.status === 'skipped').length,
        };
    });

/** The list's view of an evaluation: the same fields without its trials. */
export const getMockedEvaluationSummary = (overrides: Partial<SchemaEvaluation> = {}): SchemaEvaluationSummary => {
    const {
        trials: _trials,
        current_trial: _current,
        next_trial: _next,
        live: _live,
        ...summary
    } = getMockedEvaluation(overrides);
    return summary;
};

export const getMockedModelResult = (overrides: Partial<SchemaModelResult> = {}): SchemaModelResult => ({
    model_id: 'model-a',
    name: 'F2',
    n: 0,
    successes: 0,
    success_rate: null,
    ci_low: null,
    ci_high: null,
    planned: 0,
    aborted: 0,
    labels: {},
    trained_on_set: false,
    skipped: 0,
    not_run: 0,
    ...overrides,
});

export const getMockedCellResult = (overrides: Partial<SchemaModelSceneResult> = {}): SchemaModelSceneResult => ({
    model_id: 'model-a',
    scene_id: 's1',
    n: 0,
    successes: 0,
    success_rate: null,
    ci_low: null,
    ci_high: null,
    planned: 0,
    aborted: 0,
    labels: {},
    skipped: 0,
    ...overrides,
});
