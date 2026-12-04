// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import {
    SchemaEvaluation,
    SchemaEvaluationLabel,
    SchemaEvaluationTrial,
    SchemaModelSceneResult,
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
    return {
        id: 'evaluation-1',
        project_id: 'project-1',
        name: 'Bucket sort · today',
        scene_set_id: 'set-1',
        scenes: [getMockedScene()],
        models: [
            { model_id: 'model-a', backend: 'openvino', device: 'auto', variant: 'original', name: 'F2' },
            { model_id: 'model-b', backend: 'openvino', device: 'auto', variant: 'original', name: 'H2' },
        ],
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
        ...overrides,
        trials,
        n_trials: trials.length,
        n_scored: trials.filter((trial) => trial.status === 'scored').length,
        current_trial: current,
        next_trial: trials.find((trial) => trial.status === 'pending')?.index ?? null,
    };
};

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
    ...overrides,
});
