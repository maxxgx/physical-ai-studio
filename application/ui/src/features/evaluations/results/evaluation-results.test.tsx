// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaEvaluationResults } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import {
    getMockedCellResult,
    getMockedEvaluation,
    getMockedEvaluationTrial,
    getMockedScene,
} from '../../../test-utils/mocks/mock-evaluation';
import { render } from '../../../test-utils/render';
import { EvaluationResults, formatInterval, formatRate, highestObserved } from './evaluation-results';

/** The live session, if the test opens one: it holds the evaluation's dataset until it writes it out. */
const live: { session: { state: unknown; send: (command: unknown) => Promise<unknown> } | null } = { session: null };

rs.mock('../../runtime-session/runtime-session-provider', () => ({
    useOptionalRuntimeSession: () => live.session,
}));

const SCENES = [getMockedScene({ id: 's1', name: 'S1 · battery' }), getMockedScene({ id: 's2', name: 'S2 · chip' })];

const model = (model_id: string, name: string, n: number, successes: number, planned: number) => ({
    model_id,
    name,
    n,
    successes,
    success_rate: n ? successes / n : null,
    ci_low: n ? 0.3 : null,
    ci_high: n ? 0.9 : null,
    planned,
    outcomes: { success: successes, timeout: n - successes },
    mean_time_to_release_s: null,
});

const RESULTS: SchemaEvaluationResults = {
    evaluation_id: 'evaluation-1',
    cells: [
        getMockedCellResult({
            model_id: 'model-a',
            scene_id: 's1',
            n: 5,
            successes: 4,
            success_rate: 0.8,
            ci_low: 0.376,
            ci_high: 0.964,
            planned: 5,
        }),
        getMockedCellResult({ model_id: 'model-a', scene_id: 's2', n: 0, planned: 5 }),
        getMockedCellResult({ model_id: 'model-b', scene_id: 's1', n: 1, successes: 0, success_rate: 0, planned: 5 }),
        getMockedCellResult({ model_id: 'model-b', scene_id: 's2', n: 0, planned: 5 }),
    ],
    models: [model('model-a', 'F2', 5, 4, 10), model('model-b', 'H2', 1, 0, 10)],
};

const TRIALS = [
    getMockedEvaluationTrial({
        index: 0,
        model_id: 'model-a',
        scene_id: 's1',
        status: 'scored',
        outcome: 'success',
        grasp_attempts: 2,
        time_to_release_s: 7.4,
        episode_index: 0,
    }),
    getMockedEvaluationTrial({
        index: 1,
        model_id: 'model-a',
        scene_id: 's1',
        status: 'scored',
        outcome: 'timeout',
        episode_index: 1,
    }),
];

const renderResults = (results = RESULTS) => {
    server.use(
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}/results', () => HttpResponse.json(results)),
        // Only episode 0 is in the dataset yet.
        http.get('/api/dataset/{dataset_id}/episodes', () => HttpResponse.json([{ episode_index: 0 }] as never))
    );
    return render(<EvaluationResults evaluation={getMockedEvaluation({ scenes: SCENES, trials: TRIALS })} />, {
        route: '/projects/project-1/evaluate',
        path: '/projects/:project_id/evaluate',
    });
};

describe('EvaluationResults', () => {
    beforeEach(() => {
        live.session = null;
    });

    it('shows the replay links as soon as the session writes the episodes out, without reopening', async () => {
        let written = false;
        live.session = {
            state: { dataset: { dataset_id: 'dataset-eval', episodes_recorded: 2, is_recording: false } },
            send: rs.fn(async () => {
                written = true;
                return { ok: true };
            }),
        };
        server.use(
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}/results', () =>
                HttpResponse.json(RESULTS)
            ),
            http.get('/api/dataset/{dataset_id}/episodes', () =>
                HttpResponse.json((written ? [{ episode_index: 0 }, { episode_index: 1 }] : []) as never)
            )
        );
        render(<EvaluationResults evaluation={getMockedEvaluation({ scenes: SCENES, trials: TRIALS })} />, {
            route: '/projects/project-1/evaluate',
            path: '/projects/:project_id/evaluate',
        });

        await userEvent.click(await screen.findByRole('button', { name: /F2 on S1 · battery/ }));
        expect(await screen.findByText('Episode 1 · not yet')).toBeInTheDocument();

        await userEvent.click(screen.getByRole('button', { name: 'Save episodes for replay' }));
        expect(await screen.findByRole('link', { name: /replay episode 1/i })).toBeInTheDocument();
        expect(screen.getByRole('link', { name: /replay episode 2/i })).toBeInTheDocument();
    });

    it('shows each cell as rate and count with its Wilson interval, and empty cells as n=0', async () => {
        renderResults();

        // The S1 cell and the overall column.
        expect(await screen.findAllByText('80% · 4/5')).toHaveLength(2);
        expect(screen.getAllByText('95% CI 38–96%')).toHaveLength(1);
        expect(screen.getAllByText('— · n=0')).toHaveLength(2);
        expect(screen.getAllByText('0% · 0/1')).toHaveLength(2);
        // Overall column, with the timeouts counted.
        expect(screen.getByRole('button', { name: /F2 overall: 80% · 4\/5/ })).toHaveTextContent('1 timeout');
    });

    it('names no highest rate before the schedule is complete', async () => {
        renderResults();
        expect(await screen.findByText(/named once every planned trial is scored/)).toBeInTheDocument();
        expect(screen.queryByText('Highest observed rate')).not.toBeInTheDocument();
    });

    it('lists a cell’s trials, replaying only episodes already in the dataset', async () => {
        renderResults();

        await userEvent.click(await screen.findByRole('button', { name: /F2 on S1 · battery/ }));
        expect(screen.getByRole('heading', { name: 'F2 on S1 · battery' })).toBeInTheDocument();
        expect(screen.getByText('7.4 s')).toBeInTheDocument();
        const replay = await screen.findByRole('link', { name: /replay episode 1/i });
        expect(replay).toHaveAttribute('href', '/projects/project-1/datasets/dataset-eval/episodes/0');
        expect(screen.getByText('Episode 2 · not yet')).toBeInTheDocument();
    });
});

describe('result helpers', () => {
    it('formats rates and intervals', () => {
        expect(formatRate({ n: 5, successes: 4, success_rate: 0.8 })).toBe('80% · 4/5');
        expect(formatRate({ n: 0, successes: 0, success_rate: null })).toBe('— · n=0');
        expect(formatInterval({ n: 5, ci_low: 0.376, ci_high: 0.964 })).toBe('95% CI 38–96%');
        expect(formatInterval({ n: 0, ci_low: null, ci_high: null })).toBeNull();
    });

    it('names the highest observed rate on a complete schedule, and every model on a tie', () => {
        const complete = (a: number, b: number) => ({
            ...RESULTS,
            models: [model('model-a', 'F2', 10, a, 10), model('model-b', 'H2', 10, b, 10)],
        });
        expect(highestObserved(complete(8, 6))).toEqual(['model-a']);
        expect(highestObserved(complete(7, 7))).toEqual(['model-a', 'model-b']);
        expect(highestObserved(RESULTS)).toEqual([]);
    });
});
