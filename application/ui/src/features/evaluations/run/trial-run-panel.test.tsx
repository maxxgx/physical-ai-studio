// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { toast } from '@geti-ui/ui';
import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { $api } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial, SchemaSessionState } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import {
    getMockedEvaluation,
    getMockedEvaluationTrial,
    getMockedScene,
} from '../../../test-utils/mocks/mock-evaluation';
import { render } from '../../../test-utils/render';
import { Statuses } from '../../runtime-session/runtime-session-provider';
import { EvaluateMode } from '../evaluate-mode';
import { EvaluationProvider } from '../evaluation-context';
import { ScheduleList } from './schedule-list';
import { derivePhase } from './trial-phase';

const PROJECT_ID = 'project-1';
const EVALUATION = '/api/projects/{project_id}/evaluations/{evaluation_id}';
const TRIAL = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}';

const send = rs.fn(async () => ({ type: 'ack', request_id: '', ok: true }));

/** The session as the UI sees it: the evaluation's dataset and model A loaded, the operator in control. */
const sessionState = (overrides: Partial<SchemaSessionState> = {}): SchemaSessionState => ({
    session_id: 'session-1',
    environment: {
        environment_id: 'environment-1',
        name: 'reBot desk',
        robot_id: 'robot-1',
        leader_id: 'leader-1',
        autopilot: false,
        joint_names: [],
        cameras: [],
    },
    control: { type: 'teleop', hz: 30, grace_s: 0 },
    dataset: {
        dataset_id: 'dataset-eval',
        name: 'Eval',
        fps: 30,
        fps_fixed: false,
        is_recording: false,
        episodes_recorded: 0,
    },
    model: { model_id: 'model-a', name: 'F2', backend: 'openvino', device: 'GPU', tasks: [], variant: 'original' },
    ...overrides,
});

const session: { state: SchemaSessionState | null; statuses: Statuses } = { state: sessionState(), statuses: {} };

rs.mock('../../runtime-session/runtime-session-provider', () => ({
    failureOf: (statuses: Statuses, component: string) =>
        statuses[component]?.state === 'failed' ? (statuses[component].error ?? 'Failed') : null,
    useRuntimeSession: () => ({ state: session.state, statuses: session.statuses, send, retry: rs.fn() }),
    useOptionalRuntimeSession: () => ({ state: session.state, statuses: session.statuses, send }),
}));

/** The backend's evaluation, which the trial endpoints change as the backend would. */
let evaluation: SchemaEvaluation;
const requests: { path: string; body: unknown }[] = [];

const trialAt = (index: number) => (evaluation.trials ?? [])[index];

const setTrial = (index: number, changes: Partial<SchemaEvaluationTrial>) => {
    const trials = (evaluation.trials ?? []).map((trial) => (trial.index === index ? { ...trial, ...changes } : trial));
    evaluation = getMockedEvaluation({ ...evaluation, trials });
};

const useBackend = (trials: SchemaEvaluationTrial[]) => {
    evaluation = getMockedEvaluation({ trials });
    server.use(
        http.get('/api/settings', () => HttpResponse.json({ hotkeys: { bindings: {} } } as never)),
        http.get(EVALUATION, () => HttpResponse.json(evaluation)),
        http.get(`${EVALUATION}/results`, () =>
            HttpResponse.json({ evaluation_id: 'evaluation-1', cells: [], models: [] })
        ),
        http.post(`${TRIAL}/start`, async ({ params, request }) => {
            requests.push({ path: `start ${params.index}`, body: await request.json() });
            setTrial(Number(params.index), { status: 'running', started_at: new Date().toISOString() });
            return HttpResponse.json(trialAt(Number(params.index)));
        }),
        http.post(`${TRIAL}/outcome`, async ({ params, request }) => {
            const body = (await request.json()) as { outcome: string };
            requests.push({ path: `outcome ${params.index}`, body });
            setTrial(Number(params.index), {
                status: 'scored',
                outcome: body.outcome,
                ended_at: new Date().toISOString(),
            });
            return HttpResponse.json(trialAt(Number(params.index)));
        }),
        http.post(`${TRIAL}/reset`, ({ params }) => {
            requests.push({ path: `reset ${params.index}`, body: null });
            setTrial(Number(params.index), { status: 'pending', started_at: null });
            return HttpResponse.json(trialAt(Number(params.index)));
        })
    );
};

const renderRun = () =>
    render(
        <EvaluationProvider isActive>
            <EvaluateMode />
        </EvaluationProvider>,
        {
            route: `/projects/${PROJECT_ID}/evaluate?evaluation=evaluation-1`,
            path: '/projects/:project_id/evaluate',
        }
    );

/** The schedule of the evaluation the backend has now, beside the run panel, as the workspace shows them. */
const ScheduleFor = () => {
    const { data } = $api.useQuery('get', EVALUATION, {
        params: { path: { project_id: PROJECT_ID, evaluation_id: 'evaluation-1' } },
    });
    return data ? <ScheduleList evaluation={data} /> : null;
};

const sentControls = () =>
    send.mock.calls.filter((call: unknown[]) => (call[0] as { command: string }).command === 'set_control');

beforeEach(() => {
    send.mockClear();
    requests.length = 0;
    session.state = sessionState();
    session.statuses = {};
});

describe('TrialRunPanel', () => {
    it('starts a ready trial with Space, scores it with a digit and moves on to the next', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, model_id: 'model-a' }),
            getMockedEvaluationTrial({ index: 1, model_id: 'model-a' }),
        ]);
        renderRun();

        const start = await screen.findByRole('button', { name: /start trial 01/i });
        expect(start).toBeEnabled();
        expect(screen.getByText('Match the reference photo')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /success/i })).toBeDisabled();

        await userEvent.keyboard(' ');
        expect(await screen.findByText('Recording episode')).toBeInTheDocument();
        expect(requests[0]).toEqual({ path: 'start 0', body: { session_id: 'session-1' } });
        expect(screen.getByText(/0[01]:\d\d left/)).toBeInTheDocument();

        await userEvent.keyboard('++');
        await userEvent.keyboard('1');
        expect(await screen.findByRole('button', { name: /start trial 02/i })).toBeInTheDocument();
        expect(requests[1]).toEqual({
            path: 'outcome 0',
            body: expect.objectContaining({ outcome: 'success', grasp_attempts: 2, human_touch: false }),
        });
        expect(screen.getByText('Trial 01 · Success saved')).toBeInTheDocument();
        expect(sentControls()).toHaveLength(0);
    });

    it('scores a human touch as a failure with human_touch set', async () => {
        useBackend([getMockedEvaluationTrial({ index: 0, status: 'running', started_at: new Date().toISOString() })]);
        renderRun();

        await userEvent.click(await screen.findByRole('button', { name: /human touch/i }));
        await waitFor(() =>
            expect(requests[0]).toEqual({
                path: 'outcome 0',
                body: expect.objectContaining({ outcome: 'human touch', human_touch: true }),
            })
        );
    });

    it('ignores held keys and typing in fields', async () => {
        useBackend([getMockedEvaluationTrial({ index: 0 })]);
        renderRun();
        await screen.findByRole('button', { name: /start trial 01/i });

        fireEvent.keyDown(window, { key: ' ', repeat: true });
        const field = document.createElement('input');
        document.body.appendChild(field);
        fireEvent.keyDown(field, { key: ' ' });
        field.remove();

        await new Promise((resolve) => setTimeout(resolve, 50));
        expect(requests).toHaveLength(0);
    });

    it('keeps Start off until the trial’s model is loaded, and loads it meanwhile', async () => {
        session.state = sessionState({ model: null });
        useBackend([getMockedEvaluationTrial({ index: 0, model_id: 'model-b' })]);
        renderRun();

        expect(await screen.findByText('Loading H2…')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /start trial 01/i })).toBeDisabled();
        await waitFor(() =>
            expect(send).toHaveBeenCalledWith(expect.objectContaining({ command: 'load_model', model_id: 'model-b' }))
        );
        await userEvent.keyboard(' ');
        expect(requests).toHaveLength(0);
    });

    it('suggests Timeout when the time limit ended the trial; Enter saves it', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'stopped',
                ended_by: 'time_limit',
                started_at: new Date(Date.now() - 61_000).toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        renderRun();

        expect(await screen.findByText('Time limit reached.')).toBeInTheDocument();
        const timeout = screen.getByRole('button', { name: /timeout/i });
        expect(timeout).toHaveAttribute('aria-describedby', 'preselected-outcome');

        await userEvent.keyboard('{Enter}');
        await waitFor(() =>
            expect(requests[0]).toEqual({ path: 'outcome 0', body: expect.objectContaining({ outcome: 'timeout' }) })
        );
        expect(await screen.findByText('Trial 01 · Timeout recorded · 60 s')).toBeInTheDocument();
    });

    it('aborts a running trial with Esc through the reset endpoint, never by switching the control', async () => {
        useBackend([getMockedEvaluationTrial({ index: 0, status: 'running', started_at: new Date().toISOString() })]);
        renderRun();
        await screen.findByText('Recording episode');

        await userEvent.keyboard('{Escape}');
        await waitFor(() => expect(requests).toEqual([{ path: 'reset 0', body: null }]));
        expect(await screen.findByRole('button', { name: /start trial 01/i })).toBeInTheDocument();
        expect(sentControls()).toHaveLength(0);
    });

    it('pauses after scoring with Pause next, and resumes to reset', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', started_at: new Date().toISOString() }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        renderRun();

        await userEvent.click(await screen.findByRole('button', { name: 'Pause next' }));
        await userEvent.keyboard('2');
        expect(await screen.findByText('Evaluation paused.')).toBeInTheDocument();
        await userEvent.keyboard(' ');
        expect(requests.filter(({ path }) => path.startsWith('start'))).toHaveLength(0);

        await userEvent.click(screen.getByRole('button', { name: 'Resume' }));
        expect(await screen.findByRole('button', { name: /start trial 02/i })).toBeEnabled();
    });

    it('says the evaluation is complete with the saved count', async () => {
        useBackend([getMockedEvaluationTrial({ index: 0, status: 'scored', outcome: 'success' })]);
        evaluation = getMockedEvaluation({ ...evaluation, status: 'finished' });
        renderRun();

        expect(await screen.findByText('Evaluation complete.')).toBeInTheDocument();
        expect(screen.getByText('1 of 1 trials saved.')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'View results' })).toBeInTheDocument();
    });
});

describe('TrialRunPanel interruptions and resets', () => {
    it('shows a trial whose session closed as interrupted, with Prepare retry, never as a silent loss', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'stopped',
                ended_by: 'session_closed',
                error: 'The runtime session closed during the trial; its episode was not saved.',
                started_at: new Date(Date.now() - 5_000).toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        renderRun();

        expect(await screen.findByText('Trial interrupted.')).toBeInTheDocument();
        expect(screen.getByText(/its episode was not saved/)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /success/i })).toBeDisabled();
        await userEvent.keyboard('1');
        expect(requests).toHaveLength(0);

        await userEvent.click(screen.getByRole('button', { name: 'Prepare retry' }));
        await waitFor(() => expect(requests).toEqual([{ path: 'reset 0', body: null }]));
        expect(await screen.findByRole('button', { name: /start trial 01/i })).toBeEnabled();
    });

    it('says Saving… in the schedule as soon as the card says the time limit was reached', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'running',
                started_at: new Date(Date.now() - 61_000).toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        render(
            <EvaluationProvider isActive>
                <EvaluateMode />
                <ScheduleFor />
            </EvaluationProvider>,
            {
                route: `/projects/${PROJECT_ID}/evaluate?evaluation=evaluation-1`,
                path: '/projects/:project_id/evaluate',
            }
        );

        expect(await screen.findByText('Time limit reached')).toBeInTheDocument();
        const row = screen.getAllByRole('listitem')[0];
        await waitFor(() => expect(row).toHaveTextContent('Saving…'));
        expect(row).not.toHaveTextContent('Running');
    });

    it('resets a simulated scene from the reset card: the arm to the start pose, then the objects', async () => {
        const toastPositive = rs.spyOn(toast, 'positive').mockImplementation(() => undefined as never);
        session.state = sessionState({ control: null });
        useBackend([getMockedEvaluationTrial({ index: 0 }), getMockedEvaluationTrial({ index: 1 })]);
        evaluation = getMockedEvaluation({
            ...evaluation,
            scenes: [getMockedScene({ start: { joints: { 'shoulder_pan.pos': 10 }, sim_seed: 900004 } })],
        });
        server.use(
            http.get('/api/projects/{project_id}/robots/{robot_id}', () =>
                HttpResponse.json({ id: 'robot-1', name: 'reBot sim', type: 'MuJoCo_reBotB601_Follower' } as never)
            ),
            http.get('/api/robots/catalog', () =>
                HttpResponse.json([{ type: 'MuJoCo_reBotB601_Follower', simulation: { scenes: [] } }] as never)
            ),
            http.post(`${TRIAL}/reset-scene`, async ({ params, request }) => {
                requests.push({ path: `reset-scene ${params.index}`, body: await request.json() });
                return HttpResponse.json({ arm: 'moved', objects: 'seed', moved_s: 2.4 });
            })
        );
        renderRun();

        await userEvent.click(await screen.findByRole('button', { name: 'Reset scene' }));
        await waitFor(() =>
            expect(requests).toEqual([
                { path: 'reset-scene 0', body: { session_id: 'session-1', arm: true, objects: true } },
            ])
        );
        expect(toastPositive).toHaveBeenCalledWith(
            'Trial 01: Arm back at the start pose (2.4 s) · objects reset to the scene’s seed.',
            { timeout: 5_000 }
        );

        await userEvent.click(screen.getByRole('button', { name: 'Reset arm' }));
        await waitFor(() =>
            expect(requests.at(-1)).toEqual({
                path: 'reset-scene 0',
                body: { session_id: 'session-1', arm: true, objects: false },
            })
        );
    });

    it('tells a real arm’s operator to reset by hand', async () => {
        session.state = sessionState({ control: null });
        useBackend([getMockedEvaluationTrial({ index: 0 })]);
        server.use(
            http.get('/api/projects/{project_id}/robots/{robot_id}', () =>
                HttpResponse.json({ id: 'robot-1', name: 'reBot', type: 'reBotB601_Follower' } as never)
            ),
            http.get('/api/robots/catalog', () => HttpResponse.json([{ type: 'reBotB601_Follower' }] as never))
        );
        renderRun();

        expect(await screen.findByText('Real arm: reset it by hand or with the leader arm.')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Reset arm' })).not.toBeInTheDocument();
    });
});

describe('derivePhase', () => {
    const base = {
        state: sessionState(),
        environmentFailure: null,
        starting: null,
        saving: null,
        saveError: null,
        loadError: null,
        modelLoadingSince: null,
        isPaused: false,
    };

    it('is disconnected without a session', () => {
        const phase = derivePhase({
            ...base,
            evaluation: getMockedEvaluation(),
            state: null,
        });
        expect(phase.kind).toBe('disconnected');
    });

    it('waits for control to come back before inviting a reset', () => {
        const phase = derivePhase({
            ...base,
            evaluation: getMockedEvaluation(),
            state: sessionState({ control: { type: 'model', task: 'x', hz: 30 } as never }),
        });
        expect(phase.kind).toBe('returning');
    });

    it('reports a failed model load with its reason', () => {
        const phase = derivePhase({
            ...base,
            evaluation: getMockedEvaluation({ trials: [getMockedEvaluationTrial({ model_id: 'model-b' })] }),
            loadError: 'Out of memory',
        });
        expect(phase).toEqual(expect.objectContaining({ kind: 'loadFailed', reason: 'Out of memory' }));
    });

    it('blocks advancing on a failed save', () => {
        const phase = derivePhase({
            ...base,
            evaluation: getMockedEvaluation({
                trials: [getMockedEvaluationTrial({ status: 'stopped' }), getMockedEvaluationTrial({ index: 1 })],
            }),
            saveError: { index: 0, message: 'Disk full' },
        });
        expect(phase).toEqual(expect.objectContaining({ kind: 'saveFailed', message: 'Disk full' }));
    });
});
