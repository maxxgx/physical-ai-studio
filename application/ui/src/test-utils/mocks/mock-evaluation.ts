// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import {
    SchemaEvaluation,
    SchemaEvaluationTrial,
    SchemaModelSceneResult,
    SchemaScene,
    SchemaSceneSet,
} from '../../api/openapi-spec';

export const getMockedScene = (overrides: Partial<SchemaScene> = {}): SchemaScene => ({
    id: 's1',
    name: 'S1 · battery',
    prompt: 'Put the battery in the blue box',
    expected: 'Blue box',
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
    outcome: null,
    grasp_attempts: null,
    time_to_release_s: null,
    human_touch: false,
    notes: '',
    episode_index: null,
    ended_by: null,
    error: null,
    started_at: null,
    ended_at: null,
    ...overrides,
});

const DEFAULT_OUTCOMES = [
    { name: 'success', success: true },
    { name: 'wrong box', success: false },
    { name: 'wrong object', success: false },
    { name: 'dropped', success: false },
    { name: 'timeout', success: false },
    { name: 'human touch', success: false },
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
        outcomes: DEFAULT_OUTCOMES,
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
    outcomes: {},
    mean_time_to_release_s: null,
    ...overrides,
});
