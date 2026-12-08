// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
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
import {
    abortedNote,
    EvaluationResults,
    formatInterval,
    formatLabelCount,
    formatRate,
    highestObserved,
} from './evaluation-results';

/** The live session, if the test opens one: it holds the evaluation's dataset until it writes it out. */
const live: { session: { state: unknown; send: (command: unknown) => Promise<unknown> } | null } = { session: null };

rs.mock('../../runtime-session/runtime-session-provider', () => ({
    useOptionalRuntimeSession: () => live.session,
}));

const SCENES = [getMockedScene({ id: 's1', name: 'S1 · battery' }), getMockedScene({ id: 's2', name: 'S2 · chip' })];

const model = (model_id: string, name: string, n: number, successes: number, planned: number, aborted = 0) => ({
    model_id,
    name,
    n,
    successes,
    success_rate: n ? successes / n : null,
    ci_low: n ? 0.3 : null,
    ci_high: n ? 0.9 : null,
    planned,
    aborted,
    labels: { 'label-timeout': n - successes, 'label-slip': 1 },
    trained_on_set: false,
    skipped: 0,
    not_run: planned - n,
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
    models: [model('model-a', 'F2', 5, 4, 10, 2), model('model-b', 'H2', 1, 0, 10)],
};

const TRIALS = [
    getMockedEvaluationTrial({
        index: 0,
        model_id: 'model-a',
        scene_id: 's1',
        status: 'scored',
        result: 'success',
        label_ids: ['label-slip'],
        notes: 'Recovered after the slip',
        episode_index: 0,
    }),
    getMockedEvaluationTrial({
        index: 1,
        model_id: 'model-a',
        scene_id: 's1',
        status: 'scored',
        result: 'fail',
        label_ids: ['label-timeout'],
        aborts: 1,
        episode_index: 1,
    }),
    getMockedEvaluationTrial({
        index: 2,
        model_id: 'model-b',
        scene_id: 's1',
        status: 'scored',
        result: 'fail',
        label_ids: ['label-slip'],
        episode_index: 2,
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
        // Aborted attempts are said apart, never in the rate: 4/5 succeeded · 2 aborted.
        expect(screen.getByRole('button', { name: /F2 overall: 80% · 4\/5/ })).toHaveTextContent('2 aborted');
        expect(screen.getByText(/2 aborted, not scored/)).toBeInTheDocument();
    });

    it('counts the scored trials carrying each label, per model', async () => {
        renderResults();
        const labels = await screen.findByRole('region', { name: 'Trials carrying each label' });
        const slip = within(labels).getByRole('row', { name: /slip/i });
        expect(slip).toHaveTextContent('Slip1/51/1');
        expect(within(labels).getByRole('row', { name: /timeout/i })).toHaveTextContent('Timeout1/51/1');
        expect(within(labels).queryByRole('row', { name: /regrasp/i })).not.toBeInTheDocument();
    });

    it('filters the trials by label without changing a success rate', async () => {
        renderResults();
        await screen.findAllByText('80% · 4/5');
        const filter = screen.getByRole('group', { name: 'Show trials with these labels' });
        await userEvent.click(within(filter).getByRole('button', { name: /slip/i }));

        const trials = screen.getByRole('region', { name: 'Trials' });
        expect(within(trials).getByRole('heading')).toHaveTextContent('All models and scenes · with Slip');
        expect(within(trials).getAllByRole('row')).toHaveLength(3); // header, trial 01 (F2) and trial 03 (H2)
        expect(within(trials).getByText('Recovered after the slip')).toBeInTheDocument();
        expect(screen.getAllByText('80% · 4/5')).toHaveLength(2);
        expect(screen.getAllByText('0% · 0/1')).toHaveLength(2);
        expect(screen.getByText(/Only the list below is filtered/)).toBeInTheDocument();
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
        expect(screen.getByText('Recovered after the slip')).toBeInTheDocument();
        expect(screen.getByText('1 aborted before', { exact: false })).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Edit / note: trial 02' })).toBeInTheDocument();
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
        expect(abortedNote({ aborted: 2 })).toBe('2 aborted');
        expect(abortedNote({ aborted: 0 })).toBeNull();
        expect(formatLabelCount({ n: 10, labels: { slip: 3 } }, 'slip')).toBe('3/10');
        expect(formatLabelCount({ n: 10, labels: {} }, 'slip')).toBe('0/10');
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

describe('Editing a trial from the results', () => {
    it('sends only what changed, so a Timeout the server added after the editor opened stays', async () => {
        const stopped = getMockedEvaluationTrial({
            index: 0,
            model_id: 'model-a',
            scene_id: 's1',
            status: 'stopped',
            ended_by: 'time_limit',
            error: 'The episode was not saved: disk full',
            attempt: 1,
            label_ids: ['label-slip'],
        });
        // What the server holds: by the time the operator saves, it has added Timeout.
        let labels = ['label-slip'];
        const sent: { path: string; body: unknown }[] = [];
        server.use(
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}/results', () =>
                HttpResponse.json(RESULTS)
            ),
            http.get('/api/dataset/{dataset_id}/episodes', () => HttpResponse.json([] as never)),
            http.post(
                '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/result',
                async ({ request }) => {
                    const body = (await request.json()) as { add_label_ids: string[]; remove_label_ids: string[] };
                    sent.push({ path: 'result', body });
                    labels = [...labels.filter((id) => !body.remove_label_ids.includes(id)), ...body.add_label_ids];
                    return HttpResponse.json({ ...stopped, status: 'scored', result: 'fail', label_ids: labels });
                }
            ),
            http.patch('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}', async ({ request }) => {
                const body = (await request.json()) as { add_label_ids: string[]; remove_label_ids: string[] };
                sent.push({ path: 'annotate', body });
                labels = [...labels.filter((id) => !body.remove_label_ids.includes(id)), ...body.add_label_ids];
                return HttpResponse.json({ ...stopped, status: 'scored', result: 'fail', label_ids: labels });
            })
        );
        render(<EvaluationResults evaluation={getMockedEvaluation({ scenes: SCENES, trials: [stopped] })} />, {
            route: '/projects/project-1/evaluate',
            path: '/projects/:project_id/evaluate',
        });

        await userEvent.click(await screen.findByRole('button', { name: /F2 on S1 · battery/ }));
        await userEvent.click(screen.getByRole('button', { name: 'Edit / note: trial 01' }));
        const dialog = await screen.findByRole('dialog');
        await userEvent.click(within(dialog).getByRole('radio', { name: 'Fail' }));
        await userEvent.click(within(dialog).getByRole('button', { name: /regrasp/i }));
        labels = ['label-slip', 'label-timeout']; // the server scored the timeout meanwhile
        await userEvent.click(within(dialog).getByRole('button', { name: 'Save' }));

        // One request, with only the label put on: Timeout, unseen by the editor, stays.
        await waitFor(() => expect(sent).toHaveLength(1));
        expect(sent).toEqual([
            {
                path: 'result',
                body: { result: 'fail', attempt: 1, add_label_ids: ['label-regrasp'], remove_label_ids: [] },
            },
        ]);
        expect(labels).toEqual(['label-slip', 'label-timeout', 'label-regrasp']);
    });
});
