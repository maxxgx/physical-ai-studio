// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { toast } from '@geti-ui/ui';
import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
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
import { EditTrialButton } from '../trial-editor';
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

/** Changes a trial as the backend writes it: its revision goes up. */
const setTrial = (index: number, changes: Partial<SchemaEvaluationTrial>) => {
    const trials = (evaluation.trials ?? []).map((trial) =>
        trial.index === index ? { ...trial, ...changes, revision: (trial.revision ?? 0) + 1 } : trial
    );
    evaluation = getMockedEvaluation({ ...evaluation, trials });
};

/** Holds the next label request until ``release`` is called, to deliver responses late. */
const gate: { held: Promise<void> | null; release: () => void } = { held: null, release: () => undefined };
const holdNextLabelRequest = () => {
    gate.held = new Promise((resolve) => {
        gate.release = () => {
            gate.held = null;
            resolve();
        };
    });
};

/** While set, every read of the evaluation answers with the snapshot it took when it arrived, once released. */
const getGate: { held: Promise<void> | null; release: () => void } = { held: null, release: () => undefined };
const holdReads = () => {
    getGate.held = new Promise((resolve) => {
        getGate.release = () => {
            getGate.held = null;
            resolve();
        };
    });
};

/** The next result request fails once (a 500), as a locked database would. */
const failNextResult = { on: false };

/** While set, every read answers with this older snapshot: a poll that started before a write and lands after it. */
const staleReads: { snapshot: SchemaEvaluation | null } = { snapshot: null };

const useBackend = (trials: SchemaEvaluationTrial[], bindings: Record<string, string> = {}) => {
    evaluation = getMockedEvaluation({ trials });
    server.use(
        http.get('/api/settings', () => HttpResponse.json({ hotkeys: { bindings } } as never)),
        http.get(EVALUATION, async () => {
            const snapshot = staleReads.snapshot ?? evaluation;
            if (getGate.held !== null) {
                await getGate.held;
            }
            return HttpResponse.json(snapshot);
        }),
        http.get(`${EVALUATION}/results`, () =>
            HttpResponse.json({ evaluation_id: 'evaluation-1', cells: [], models: [] })
        ),
        http.post(`${TRIAL}/start`, async ({ params, request }) => {
            requests.push({ path: `start ${params.index}`, body: await request.json() });
            setTrial(Number(params.index), {
                status: 'running',
                started_at: new Date().toISOString(),
                attempt: (trialAt(Number(params.index)).attempt ?? 0) + 1,
            });
            return HttpResponse.json(trialAt(Number(params.index)));
        }),
        http.post(`${TRIAL}/result`, async ({ params, request }) => {
            const body = (await request.json()) as {
                result: 'success' | 'fail' | null;
                attempt?: number;
                label_ids?: string[];
                add_label_ids?: string[];
                remove_label_ids?: string[];
                notes?: string;
            };
            requests.push({ path: `result ${params.index}`, body });
            if (failNextResult.on) {
                failNextResult.on = false;
                return HttpResponse.json({ error_code: 'db', message: 'Database is locked' } as never, { status: 500 });
            }
            const trial = trialAt(Number(params.index));
            if (body.attempt !== undefined && body.attempt !== trial.attempt) {
                return HttpResponse.json({ error_code: 'stale_attempt', message: 'Started again' } as never, {
                    status: 409,
                });
            }
            const kept = (body.label_ids ?? trial.label_ids ?? []).filter(
                (id) => !(body.remove_label_ids ?? []).includes(id)
            );
            setTrial(Number(params.index), {
                status: 'scored',
                result: body.result ?? trial.result,
                label_ids: [...kept, ...(body.add_label_ids ?? []).filter((id) => !kept.includes(id))],
                notes: body.notes ?? trial.notes,
                ended_at: trial.ended_at ?? new Date().toISOString(),
            });
            return HttpResponse.json(trialAt(Number(params.index)));
        }),
        http.patch(TRIAL, async ({ params, request }) => {
            const body = (await request.json()) as {
                attempt: number;
                add_label_ids?: string[];
                remove_label_ids?: string[];
                notes?: string;
            };
            requests.push({ path: `annotate ${params.index}`, body });
            if (gate.held !== null) {
                await gate.held;
            }
            const trial = trialAt(Number(params.index));
            if (body.attempt !== trial.attempt) {
                return HttpResponse.json({ error_code: 'stale_attempt', message: 'Started again' } as never, {
                    status: 409,
                });
            }
            const kept = (trial.label_ids ?? []).filter((id) => !(body.remove_label_ids ?? []).includes(id));
            const added = (body.add_label_ids ?? []).filter((id) => !kept.includes(id));
            setTrial(Number(params.index), {
                label_ids: [...kept, ...added],
                ...(body.notes !== undefined ? { notes: body.notes } : {}),
            });
            return HttpResponse.json(trialAt(Number(params.index)));
        }),
        http.post(`${TRIAL}/abort`, async ({ params, request }) => {
            requests.push({ path: `abort ${params.index}`, body: await request.json() });
            setTrial(Number(params.index), { status: 'pending', started_at: null });
            return HttpResponse.json(trialAt(Number(params.index)));
        }),
        http.post(`${TRIAL}/reset`, async ({ params, request }) => {
            requests.push({ path: `reset ${params.index}`, body: await request.json() });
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
    gate.held = null;
    getGate.held = null;
    staleReads.snapshot = null;
    failNextResult.on = false;
    requests.length = 0;
    session.state = sessionState();
    session.statuses = {};
});

describe('TrialRunPanel', () => {
    it('starts a ready trial with Space, labels it without stopping it, and ends it with S', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, model_id: 'model-a' }),
            getMockedEvaluationTrial({ index: 1, model_id: 'model-a' }),
        ]);
        renderRun();

        const start = await screen.findByRole('button', { name: /start trial 01/i });
        expect(start).toBeEnabled();
        expect(screen.getByText('Match the reference photo')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /success/i })).toBeDisabled();
        // Abort is always on screen, and only works while a trial runs.
        expect(screen.getByRole('button', { name: /abort · not scored/i })).toBeDisabled();

        await userEvent.keyboard(' ');
        expect(await screen.findByText('Recording episode')).toBeInTheDocument();
        expect(requests[0]).toEqual({ path: 'start 0', body: { session_id: 'session-1', attempt: 0 } });
        expect(screen.getByText(/0[01]:\d\d left/)).toBeInTheDocument();

        // The prototype's outcome digits are gone.
        await userEvent.keyboard('1');
        // D toggles Slip on the running trial: it saves, and the trial keeps running.
        await userEvent.keyboard('d');
        await waitFor(() =>
            expect(requests[1]).toEqual({
                path: 'annotate 0',
                body: { attempt: 1, add_label_ids: ['label-slip'], remove_label_ids: [] },
            })
        );
        const slip = screen.getByRole('button', { name: /slip/i });
        await waitFor(() => expect(slip).toHaveAttribute('aria-pressed', 'true'));
        expect(screen.getByText('Recording episode')).toBeInTheDocument();
        expect(requests).toHaveLength(2);

        await userEvent.keyboard('s');
        expect(await screen.findByRole('button', { name: /start trial 02/i })).toBeInTheDocument();
        // S sends the result only: the labels are already the trial's.
        expect(requests[2]).toEqual({ path: 'result 0', body: { result: 'success', attempt: 1 } });
        expect(screen.getByText('#01 saved · Success · Slip')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Edit / note: trial 01' })).toBeInTheDocument();
        expect(sentControls()).toHaveLength(0);
    });

    it('ends a trial as Fail with the button, carrying the labels tapped with the mouse', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
        ]);
        renderRun();

        const regrasp = await screen.findByRole('button', { name: /regrasp/i });
        expect(regrasp).toHaveAttribute('aria-pressed', 'false');
        await userEvent.click(regrasp);
        await waitFor(() => expect(regrasp).toHaveAttribute('aria-pressed', 'true'));
        await userEvent.click(screen.getByRole('button', { name: /^F\s*Fail$/ }));
        await waitFor(() =>
            expect(requests.at(-1)).toEqual({
                path: 'result 0',
                body: { result: 'fail', attempt: 1 },
            })
        );
    });

    it('edits the result, labels and note of the trial it was opened for, and Esc there never aborts', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'scored',
                result: 'fail',
                attempt: 1,
                label_ids: ['label-slip'],
                ended_at: new Date().toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
        ]);
        renderRun();

        expect(await screen.findByText('#01 saved · Fail · Slip')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: 'Edit / note: trial 01' }));
        const dialog = await screen.findByRole('dialog');
        await userEvent.click(within(dialog).getByRole('radio', { name: 'Success' }));
        await userEvent.click(within(dialog).getByRole('button', { name: /regrasp/i }));
        await userEvent.type(within(dialog).getByRole('textbox', { name: 'Note' }), 'Recovered after the slip');
        await userEvent.keyboard('{Escape}');
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
        expect(requests).toHaveLength(0); // closing the editor neither saved nor aborted the running trial

        await userEvent.click(screen.getByRole('button', { name: 'Edit / note: trial 01' }));
        const again = await screen.findByRole('dialog');
        await userEvent.click(within(again).getByRole('radio', { name: 'Success' }));
        await userEvent.click(within(again).getByRole('button', { name: /regrasp/i }));
        await userEvent.type(within(again).getByRole('textbox', { name: 'Note' }), 'Recovered');
        await userEvent.click(within(again).getByRole('button', { name: 'Save' }));
        // One request: the result, Regrasp on and the note; never a snapshot of every label.
        await waitFor(() =>
            expect(requests).toEqual([
                {
                    path: 'result 0',
                    body: {
                        result: 'success',
                        attempt: 1,
                        add_label_ids: ['label-regrasp'],
                        remove_label_ids: [],
                        notes: 'Recovered',
                    },
                },
            ])
        );
        expect(await screen.findByText('#01 saved · Success · Slip, Regrasp · note')).toBeInTheDocument();
        expect(screen.getByText('Recording episode')).toBeInTheDocument();
    });

    it('never offers Timeout on the run screen, not even by a key it was given', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
        ]);
        // An evaluation made through the API may give Timeout a key: it still toggles nothing.
        evaluation = getMockedEvaluation({
            ...evaluation,
            labels: evaluation.labels.map((label) => (label.builtin === 'timeout' ? { ...label, key: 't' } : label)),
        });
        renderRun();

        const chips = await screen.findByText('Labels · tap without stopping the trial');
        const group = chips.parentElement as HTMLElement;
        expect(
            within(group)
                .getAllByRole('button')
                .map((chip) => chip.textContent)
        ).toEqual(['SlipD', 'Regrasp']);
        expect(within(group).queryByRole('button', { name: /timeout/i })).not.toBeInTheDocument();
        await userEvent.keyboard('t');
        await new Promise((resolve) => setTimeout(resolve, 100));
        expect(requests).toHaveLength(0);
    });

    it('offers Timeout in the editor only to take it off a trial the time limit ended', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'scored',
                result: 'success',
                ended_by: 'operator',
                attempt: 1,
                ended_at: new Date().toISOString(),
            }),
            getMockedEvaluationTrial({
                index: 1,
                status: 'scored',
                result: 'fail',
                ended_by: 'time_limit',
                attempt: 1,
                label_ids: ['label-timeout'],
                ended_at: new Date().toISOString(),
            }),
            getMockedEvaluationTrial({ index: 2 }),
        ]);
        renderRun();

        // Trial 02 ran out of time: Timeout is on, and the operator corrects it away.
        await userEvent.click(await screen.findByRole('button', { name: 'Edit / note: trial 02' }));
        const timedOut = await screen.findByRole('dialog');
        const timeout = within(timedOut).getByRole('button', { name: /timeout/i });
        expect(timeout).toHaveAttribute('aria-pressed', 'true');
        await userEvent.click(within(timedOut).getByRole('radio', { name: 'Success' }));
        await userEvent.click(timeout);
        await userEvent.click(within(timedOut).getByRole('button', { name: 'Save' }));
        await waitFor(() =>
            expect(requests).toEqual([
                {
                    path: 'result 1',
                    body: { result: 'success', attempt: 1, add_label_ids: [], remove_label_ids: ['label-timeout'] },
                },
            ])
        );
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());

        // Trial 01, a Success the operator scored, never gets the chip.
        setTrial(1, { label_ids: [], result: 'success' });
        const success = trialAt(0);
        render(<EditTrialButton evaluation={evaluation} trial={success} label='Edit trial 01' />, {
            route: `/projects/${PROJECT_ID}/evaluate`,
            path: '/projects/:project_id/evaluate',
        });
        await userEvent.click(screen.getByRole('button', { name: 'Edit trial 01: trial 01' }));
        const scored = await screen.findByRole('dialog');
        expect(within(scored).getByRole('button', { name: /slip/i })).toBeInTheDocument();
        expect(within(scored).queryByRole('button', { name: /timeout/i })).not.toBeInTheDocument();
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

    it('shows a trial past its time limit as saving, then the Fail · Timeout the backend saved with the stop', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'running',
                attempt: 1,
                started_at: new Date(Date.now() - 61_000).toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        renderRun();

        expect(await screen.findByText('Time limit reached')).toBeInTheDocument();
        expect(screen.getByText('Saving the episode…')).toBeInTheDocument();
        // Stopped and scored in one commit on the backend; the screen reads it while the trial runs.
        setTrial(0, {
            status: 'scored',
            result: 'fail',
            ended_by: 'time_limit',
            label_ids: ['label-timeout'],
            ended_at: new Date().toISOString(),
        });
        expect(await screen.findByText('#01 saved · Fail · Timeout', {}, { timeout: 3000 })).toBeInTheDocument();
        expect(requests).toHaveLength(0);
    });

    it('aborts the running attempt with Esc through the abort endpoint, never by switching the control', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
        ]);
        renderRun();
        await screen.findByText('Recording episode');

        await userEvent.keyboard('{Escape}');
        await waitFor(() => expect(requests).toEqual([{ path: 'abort 0', body: { attempt: 1 } }]));
        expect(await screen.findByRole('button', { name: /start trial 01/i })).toBeInTheDocument();
        expect(sentControls()).toHaveLength(0);
    });

    it('pauses after scoring with Pause next, and resumes to reset', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        renderRun();

        await userEvent.click(await screen.findByRole('button', { name: 'Pause next' }));
        await userEvent.keyboard('f');
        expect(await screen.findByText('Evaluation paused.')).toBeInTheDocument();
        await userEvent.keyboard(' ');
        expect(requests.filter(({ path }) => path.startsWith('start'))).toHaveLength(0);

        await userEvent.click(screen.getByRole('button', { name: 'Resume' }));
        expect(await screen.findByRole('button', { name: /start trial 02/i })).toBeEnabled();
    });

    it('says the evaluation is complete with the saved count', async () => {
        useBackend([getMockedEvaluationTrial({ index: 0, status: 'scored', result: 'success' })]);
        evaluation = getMockedEvaluation({ ...evaluation, status: 'finished' });
        renderRun();

        expect(await screen.findByText('Evaluation complete.')).toBeInTheDocument();
        expect(screen.getByText('1 of 1 trials saved.')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'View results' })).toBeInTheDocument();
    });
});

describe('TrialRunPanel label writes and score transitions', () => {
    it('sends S at once, ahead of a label request and a read held open; taps of the attempt stay in order', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
        ]);
        renderRun();
        await screen.findByText('Recording episode');

        holdNextLabelRequest(); // the first tap's response comes late
        holdReads(); // and so does every read of the evaluation
        await userEvent.keyboard('d');
        await userEvent.click(screen.getByRole('button', { name: /regrasp/i }));
        await userEvent.keyboard('s');
        // S goes out at once: model control ends without waiting for labels or reads. Regrasp waits for Slip.
        await waitFor(() => expect(requests.map(({ path }) => path)).toEqual(['annotate 0', 'result 0']));
        expect(requests[1].body).toEqual({ result: 'success', attempt: 1 });

        gate.release();
        getGate.release();
        await waitFor(() => expect(requests.map(({ path }) => path)).toEqual(['annotate 0', 'result 0', 'annotate 0']));
        expect(requests[2].body).toEqual({ attempt: 1, add_label_ids: ['label-regrasp'], remove_label_ids: [] });
        // The taps landed on the scored attempt; nothing was lost.
        expect(trialAt(0)).toEqual(
            expect.objectContaining({ result: 'success', label_ids: ['label-slip', 'label-regrasp'] })
        );
    });

    it('keeps the PATCH answer over a read that started before it, so the next tap takes the label off', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
        ]);
        renderRun();
        await screen.findByText('Recording episode');

        staleReads.snapshot = evaluation; // reads from now on answer with the trial before the tap
        await userEvent.keyboard('d');
        await waitFor(() => expect(requests).toHaveLength(1));
        await new Promise((resolve) => setTimeout(resolve, 1300)); // a poll or two land, both stale
        const slip = screen.getByRole('button', { name: /slip/i });
        expect(slip).toHaveAttribute('aria-pressed', 'true');

        await userEvent.keyboard('d');
        await waitFor(() => expect(requests).toHaveLength(2));
        expect(requests[1].body).toEqual({ attempt: 1, add_label_ids: [], remove_label_ids: ['label-slip'] });
    });

    it('keeps the editor on the trial it opened for when a newer trial times out meanwhile', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'scored',
                result: 'fail',
                attempt: 1,
                label_ids: ['label-slip'],
                ended_at: new Date(Date.now() - 60_000).toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
            getMockedEvaluationTrial({ index: 2 }),
        ]);
        renderRun();

        await userEvent.click(await screen.findByRole('button', { name: 'Edit / note: trial 01' }));
        const dialog = await screen.findByRole('dialog');
        await userEvent.type(within(dialog).getByRole('textbox', { name: 'Note' }), 'Slipped at the rim');
        // Trial 02 times out on the backend while the editor is open: the saved line moves on to it.
        setTrial(1, {
            status: 'scored',
            result: 'fail',
            ended_by: 'time_limit',
            label_ids: ['label-timeout'],
            ended_at: new Date().toISOString(),
        });
        expect(await screen.findByText('#02 saved · Fail · Timeout', {}, { timeout: 3000 })).toBeInTheDocument();
        expect(within(dialog).getByRole('heading')).toHaveTextContent('Trial 01');

        await userEvent.click(within(dialog).getByRole('button', { name: 'Save' }));
        await waitFor(() =>
            expect(requests).toEqual([
                {
                    path: 'result 0',
                    body: {
                        result: null,
                        attempt: 1,
                        add_label_ids: [],
                        remove_label_ids: [],
                        notes: 'Slipped at the rim',
                    },
                },
            ])
        );
        expect(trialAt(1)).toEqual(expect.objectContaining({ label_ids: ['label-timeout'], notes: '' }));
    });

    it('keeps the editor and its draft when the final trial times out and the evaluation completes', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'scored',
                result: 'fail',
                attempt: 1,
                label_ids: ['label-slip'],
                ended_at: new Date(Date.now() - 60_000).toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
        ]);
        renderRun();

        await userEvent.click(await screen.findByRole('button', { name: 'Edit / note: trial 01' }));
        const dialog = await screen.findByRole('dialog');
        await userEvent.type(within(dialog).getByRole('textbox', { name: 'Note' }), 'Slipped at the rim');
        // The final trial times out: the evaluation is complete.
        setTrial(1, {
            status: 'scored',
            result: 'fail',
            ended_by: 'time_limit',
            label_ids: ['label-timeout'],
            ended_at: new Date().toISOString(),
        });
        evaluation = getMockedEvaluation({ ...evaluation, status: 'finished' });
        expect(await screen.findByText('Evaluation complete.', {}, { timeout: 3000 })).toBeInTheDocument();
        const still = screen.getByRole('dialog');
        expect(within(still).getByRole('textbox', { name: 'Note' })).toHaveValue('Slipped at the rim');

        await userEvent.click(within(still).getByRole('button', { name: 'Save' }));
        await waitFor(() =>
            expect(requests).toEqual([
                {
                    path: 'result 0',
                    body: {
                        result: null,
                        attempt: 1,
                        add_label_ids: [],
                        remove_label_ids: [],
                        notes: 'Slipped at the rim',
                    },
                },
            ])
        );
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    });

    it('leaves the result out of a note-only save, so a correction made elsewhere stands', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'scored',
                result: 'fail',
                attempt: 1,
                ended_at: new Date().toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        renderRun();

        await userEvent.click(await screen.findByRole('button', { name: 'Edit / note: trial 01' }));
        const dialog = await screen.findByRole('dialog');
        setTrial(0, { result: 'success' }); // corrected to Success elsewhere while this editor shows Fail
        await userEvent.type(within(dialog).getByRole('textbox', { name: 'Note' }), 'Recovered');
        await userEvent.click(within(dialog).getByRole('button', { name: 'Save' }));
        await waitFor(() => expect(requests).toHaveLength(1));
        expect(requests[0].body).toEqual({
            result: null,
            attempt: 1,
            add_label_ids: [],
            remove_label_ids: [],
            notes: 'Recovered',
        });
        expect(trialAt(0)).toEqual(expect.objectContaining({ result: 'success', notes: 'Recovered' }));
    });

    it('sends what the editor shows on a retry after a failed save, a changed result included', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'scored',
                result: 'fail',
                attempt: 1,
                label_ids: ['label-slip'],
                ended_at: new Date().toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        renderRun();

        await userEvent.click(await screen.findByRole('button', { name: 'Edit / note: trial 01' }));
        const dialog = await screen.findByRole('dialog');
        await userEvent.click(within(dialog).getByRole('button', { name: /regrasp/i }));
        failNextResult.on = true;
        await userEvent.click(within(dialog).getByRole('button', { name: 'Save' }));
        expect(await within(dialog).findByRole('alert')).toHaveTextContent('Database is locked');
        expect(trialAt(0).label_ids).toEqual(['label-slip']); // nothing applied

        await userEvent.click(within(dialog).getByRole('radio', { name: 'Success' }));
        await userEvent.click(within(dialog).getByRole('button', { name: 'Retry save' }));
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
        expect(requests.map(({ body }) => (body as { result: string | null }).result)).toEqual([null, 'success']);
        expect(trialAt(0)).toEqual(
            expect.objectContaining({ result: 'success', label_ids: ['label-slip', 'label-regrasp'] })
        );
    });

    it('a tap and its undo arrive in order, so the label ends off', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
        ]);
        renderRun();
        await screen.findByText('Recording episode');

        holdNextLabelRequest();
        await userEvent.keyboard('dd');
        expect(screen.getByRole('button', { name: /slip/i })).toHaveAttribute('aria-pressed', 'false');
        gate.release();
        await waitFor(() => expect(requests).toHaveLength(2));
        expect(requests.map(({ body }) => body)).toEqual([
            { attempt: 1, add_label_ids: ['label-slip'], remove_label_ids: [] },
            { attempt: 1, add_label_ids: [], remove_label_ids: ['label-slip'] },
        ]);
        await waitFor(() => expect(trialAt(0).label_ids).toEqual([]));
    });

    it('pauses after a timeout the backend saved, and points Edit / note at that trial, not the one before', async () => {
        useBackend([
            getMockedEvaluationTrial({ index: 0, status: 'running', attempt: 1, started_at: new Date().toISOString() }),
            getMockedEvaluationTrial({ index: 1 }),
            getMockedEvaluationTrial({ index: 2 }),
        ]);
        renderRun();
        await screen.findByText('Recording episode');
        await userEvent.keyboard('f');
        expect(await screen.findByText('#01 saved · Fail')).toBeInTheDocument();

        await userEvent.keyboard(' ');
        expect(await screen.findByText('Recording episode')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: 'Pause next' }));
        // The time limit ends trial 02 on the backend; the screen learns it by polling.
        setTrial(1, {
            status: 'scored',
            result: 'fail',
            ended_by: 'time_limit',
            label_ids: ['label-timeout'],
            ended_at: new Date().toISOString(),
        });
        expect(await screen.findByText('Evaluation paused.', {}, { timeout: 3000 })).toBeInTheDocument();
        expect(screen.getByText('#02 saved · Fail · Timeout')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Edit / note: trial 02' })).toBeInTheDocument();
    });

    it('lets the operator score a timeout the backend left stopped because the episode was not saved', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'stopped',
                ended_by: 'time_limit',
                attempt: 1,
                error: 'The episode was not saved: disk full',
                started_at: new Date(Date.now() - 600_000).toISOString(),
                ended_at: new Date(Date.now() - 540_000).toISOString(),
            }),
        ]);
        renderRun();

        expect(await screen.findByText(/Not scored yet: Success or Fail\?/)).toBeInTheDocument();
        await userEvent.keyboard('f');
        await waitFor(() => expect(requests).toEqual([{ path: 'result 0', body: { result: 'fail', attempt: 1 } }]));
    });

    it('keeps Start on a key Success would have had, and says Success has none', async () => {
        useBackend([getMockedEvaluationTrial({ index: 0 })], { 'evaluation.start_trial': 'S' });
        renderRun();

        const note = await screen.findByRole('note', { name: 'Key conflicts' });
        expect(note).toHaveTextContent('S is Start trial, so Score trial Success has no key');
        await waitFor(() => expect(screen.getByRole('button', { name: /start trial 01/i })).toBeEnabled());
        await userEvent.keyboard('s');
        await waitFor(() =>
            expect(requests[0]).toEqual({ path: 'start 0', body: { session_id: 'session-1', attempt: 0 } })
        );
        expect(screen.getByRole('button', { name: /success/i })).not.toHaveAttribute('aria-keyshortcuts');
    });

    it('drops a label key a Studio hotkey has taken since setup, and says so', async () => {
        useBackend(
            [
                getMockedEvaluationTrial({
                    index: 0,
                    status: 'running',
                    attempt: 1,
                    started_at: new Date().toISOString(),
                }),
            ],
            { 'recording.start_episode': 'D' }
        );
        renderRun();

        expect(await screen.findByRole('note', { name: 'Key conflicts' })).toHaveTextContent(
            'D is Start episode, so it does not toggle Slip.'
        );
        await userEvent.keyboard('d');
        await new Promise((resolve) => setTimeout(resolve, 50));
        expect(requests).toHaveLength(0);
    });
});

describe('TrialRunPanel interruptions and resets', () => {
    it('shows a trial whose session closed as interrupted, with Prepare retry, never as a silent loss', async () => {
        useBackend([
            getMockedEvaluationTrial({
                index: 0,
                status: 'stopped',
                ended_by: 'session_closed',
                attempt: 1,
                error: 'The runtime session closed during the trial; its episode was not saved.',
                started_at: new Date(Date.now() - 5_000).toISOString(),
            }),
            getMockedEvaluationTrial({ index: 1 }),
        ]);
        renderRun();

        expect(await screen.findByText('Trial interrupted.')).toBeInTheDocument();
        expect(screen.getByText(/its episode was not saved/)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /success/i })).toBeDisabled();
        await userEvent.keyboard('s');
        expect(requests).toHaveLength(0);

        await userEvent.click(screen.getByRole('button', { name: 'Prepare retry' }));
        await waitFor(() => expect(requests).toEqual([{ path: 'reset 0', body: { attempt: 1 } }]));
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
