import { afterEach, describe, expect, it, rs } from '@rstest/core';
import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaEvaluationTrial } from '../../../api/openapi-spec';
import { apiError } from '../../../test-utils/mocks/mock-api-error';
import {
    getMockedEvaluation,
    getMockedEvaluationTrial,
    getMockedLiveTrial,
    getMockedScene,
} from '../../../test-utils/mocks/mock-evaluation';
import { getMockedSessionEnvironment, getMockedSessionState } from '../../../test-utils/mocks/mock-observation';
import { gate, renderRunPage } from '../../../test-utils/run-page-harness';
import { STUCK_AFTER_MS } from './use-leave';

const MODELS = [
    { model_id: 'model-a', backend: 'openvino', device: 'auto', variant: 'original' as const, name: 'pi05 SPS (s26c)' },
];
const SCENES = [getMockedScene({ id: 's1', name: 'Scene 1', photo: null, start: null })];

const evaluationWith = (first: Partial<SchemaEvaluationTrial>, live: boolean) =>
    getMockedEvaluation({
        models: MODELS,
        scenes: SCENES,
        trials: [
            getMockedEvaluationTrial({ index: 0, model_id: 'model-a', scene_id: 's1', ...first }),
            getMockedEvaluationTrial({ index: 1, model_id: 'model-a', scene_id: 's1' }),
        ],
        live: live ? getMockedLiveTrial({ index: 0, phase: 'running' }) : null,
    });

const RUNNING = { status: 'running' as const, attempt: 1, started_at: new Date().toISOString() };
const AFTER_ABORT = { status: 'pending' as const, attempt: 1, aborts: 1 };

const state = (connected = true) =>
    getMockedSessionState({
        environment: connected ? getMockedSessionEnvironment({ cameras: [] }) : null,
        model: { model_id: 'model-a', name: 'a', backend: 'openvino', device: 'auto', variant: 'original', tasks: [] },
        control: connected ? ({ type: 'model', hz: 15 } as never) : null,
    });

const location = () => screen.getByTestId('location').textContent;
const RUN_PATH = '/projects/project-1/evaluations/evaluation-1/run';

afterEach(() => {
    rs.useRealTimers();
});

describe('Leaving the run page', () => {
    it('waits for the hold acknowledgement on every way out, and no timer leaves', async () => {
        const held = gate();
        const view = renderRunPage({
            evaluation: evaluationWith(RUNNING, true),
            state: state(),
            simulated: true,
            answers: {
                abort: async () => {
                    await held.promise;
                    return undefined;
                },
            },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Stop trial/ }));
        expect(await screen.findByRole('button', { name: /Stopping…/ })).toBeInTheDocument();

        // Back.
        await userEvent.click(screen.getByRole('button', { name: 'Back' }));
        expect(await screen.findByText('Leaving once the arm is held')).toBeInTheDocument();
        // A link elsewhere (the header tabs, browser back): held up the same way.
        await userEvent.click(screen.getByRole('link', { name: 'Go to models' }));
        // ⋮ exits are off while the arm is not held.
        await userEvent.click(screen.getByRole('button', { name: 'More' }));
        for (const name of ['Leave, resume later', 'Finish early…']) {
            expect(await screen.findByRole('menuitem', { name })).toHaveAttribute('aria-disabled', 'true');
        }
        await userEvent.keyboard('{Escape}');

        rs.useFakeTimers();
        await act(async () => {
            rs.advanceTimersByTime(60_000);
        });
        rs.useRealTimers();
        expect(location()).toBe(RUN_PATH);
        expect(screen.getByText('Leaving once the arm is held')).toBeInTheDocument();

        // The hold is acknowledged: the server has the trial back as pending, and the page goes.
        await view.setEvaluation(evaluationWith(AFTER_ABORT, false));
        await act(async () => held.release());
        await waitFor(() => expect(location()).not.toBe(RUN_PATH));
        expect(view.requests.filter(({ path }) => path.startsWith('abort'))).toHaveLength(1);
    });

    it('asks before stopping a trial the model drives, and Keep running stays', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(RUNNING, true), state: state(), simulated: true });
        await userEvent.click(await screen.findByRole('button', { name: 'Back' }));

        const dialog = await screen.findByRole('alertdialog');
        expect(dialog).toHaveTextContent('Stop trial 01 and leave?');
        await userEvent.click(within(dialog).getByRole('button', { name: 'Keep running' }));
        expect(location()).toBe(RUN_PATH);
        expect(view.requests.some(({ path }) => path.startsWith('abort'))).toBe(false);
    });

    it('offers End session after 5 s of stopping, and leaves only once the teardown is confirmed', async () => {
        const held = gate();
        let endAnswers = 0;
        const view = renderRunPage({
            evaluation: evaluationWith(RUNNING, true),
            state: state(),
            simulated: true,
            answers: {
                abort: async () => {
                    await held.promise;
                    return undefined;
                },
                end: () => {
                    endAnswers += 1;
                    return endAnswers === 1 ? apiError(504, 'teardown_unconfirmed') : undefined;
                },
            },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Stop trial/ }));
        expect(screen.queryByRole('button', { name: 'End session…' })).not.toBeInTheDocument();

        await userEvent.click(
            await screen.findByRole('button', { name: 'End session…' }, { timeout: STUCK_AFTER_MS + 2000 })
        );
        await userEvent.click(
            within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'End session' })
        );

        // 504: not confirmed, so the page stays on Ending session… and asks again.
        await waitFor(() => expect(endAnswers).toBe(1));
        expect(await screen.findAllByText('Ending session…')).not.toHaveLength(0);
        expect(location()).toBe(RUN_PATH);

        await waitFor(() => expect(endAnswers).toBe(2), { timeout: 8000 });
        await waitFor(() => expect(location()).toBe('/projects/project-1/evaluations/evaluation-1'));
        expect(view.requests.filter(({ path }) => path.startsWith('end'))).toHaveLength(2);
    }, 15_000);

    it('says Checking arm state when the session is gone, and leaves once the server ends the trial', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(RUNNING, true), state: state(false), simulated: true });
        await userEvent.click(await screen.findByRole('button', { name: 'Back' }));

        expect(await screen.findByText('Checking arm state')).toBeInTheDocument();
        expect(location()).toBe(RUN_PATH);

        await view.setEvaluation(evaluationWith({ status: 'stopped', attempt: 1, ended_by: 'session_closed' }, false));
        await waitFor(() => expect(location()).not.toBe(RUN_PATH));
    });

    it('shows Stop after a reload during a running trial, never Prepare trial', async () => {
        renderRunPage({ evaluation: evaluationWith(RUNNING, true), state: state(), simulated: true });

        expect(await screen.findByRole('button', { name: /Stop trial/ })).toBeInTheDocument();
        expect(screen.queryByRole('heading', { name: /Prepare trial/ })).not.toBeInTheDocument();
    });

    it('stays on Stopping… when the arm does not confirm the hold (409 hold_unconfirmed), and offers End session', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(RUNNING, true),
            state: state(),
            simulated: true,
            answers: { result: () => apiError(409, 'hold_unconfirmed', 'The arm did not confirm it holds') },
        });
        await screen.findByRole('button', { name: /Stop trial/ });
        await userEvent.keyboard('s');
        await waitFor(() => expect(view.requests.some(({ path }) => path === 'result 0')).toBe(true));

        // The server puts the trial back to running; the page still says Stopping…, quietly.
        await view.setEvaluation(evaluationWith(RUNNING, true));
        expect(await screen.findByRole('button', { name: /Stopping…/ })).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Stop trial/ })).not.toBeInTheDocument();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        expect(
            await screen.findByRole('button', { name: 'End session…' }, { timeout: STUCK_AFTER_MS + 2000 })
        ).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /Stopping…/ })).toBeInTheDocument();
    }, 15_000);

    it('binds Esc during Starting… to the Start in flight, and aborts the attempt it acknowledges (never 0)', async () => {
        const held = gate();
        const view = renderRunPage({
            evaluation: evaluationWith({ status: 'pending', attempt: 0 }, false),
            state: state(),
            simulated: true,
            answers: {
                start: async (trial) => {
                    await held.promise;
                    return HttpResponse.json({ ...trial, attempt: 1 } as never);
                },
            },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await screen.findByRole('button', { name: /^Start trial 01/ }));
        expect(await screen.findByText('Starting…')).toBeInTheDocument();

        await userEvent.keyboard('{Escape}');
        expect(await screen.findByRole('button', { name: /Stopping…/ })).toBeInTheDocument();
        expect(view.requests.some(({ path }) => path.startsWith('abort'))).toBe(false);

        await act(async () => held.release());
        await waitFor(() => expect(view.requests.find(({ path }) => path === 'abort 0')?.body).toEqual({ attempt: 1 }));
    });

    it('stops nothing when the Start in flight is refused, and says nothing about it', async () => {
        const held = gate();
        const view = renderRunPage({
            evaluation: evaluationWith({ status: 'pending', attempt: 0 }, false),
            state: state(),
            simulated: true,
            answers: {
                start: async () => {
                    await held.promise;
                    return apiError(409, 'start_failed', 'The control did not load', { half: 'control' });
                },
            },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await screen.findByRole('button', { name: /^Start trial 01/ }));
        await userEvent.keyboard('{Escape}');
        await act(async () => held.release());

        expect(await screen.findByRole('heading', { name: 'Prepare trial 01' })).toBeInTheDocument();
        expect(view.requests.some(({ path }) => path.startsWith('abort'))).toBe(false);
    });

    it('keeps Stopping… when the server refuses the stop while it still runs the trial', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(RUNNING, true),
            state: state(),
            simulated: true,
            answers: { abort: () => apiError(409, 'stale_attempt', 'Started again') },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Stop trial/ }));
        await waitFor(() => expect(view.requests.some(({ path }) => path === 'abort 0')).toBe(true));
        await view.setEvaluation(evaluationWith(RUNNING, true));

        expect(await screen.findByRole('button', { name: /Stopping…/ })).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Stop trial/ })).not.toBeInTheDocument();
    });

    it("ends the session that drives the trial, not this tab's own", async () => {
        const held = gate();
        const evaluation = evaluationWith(RUNNING, true);
        evaluation.live = getMockedLiveTrial({ index: 0, phase: 'running', session_id: 'session-driving' });
        const view = renderRunPage({
            evaluation,
            state: state(),
            simulated: true,
            answers: {
                abort: async () => {
                    await held.promise;
                    return undefined;
                },
            },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Stop trial/ }));
        await userEvent.click(
            await screen.findByRole('button', { name: 'End session…' }, { timeout: STUCK_AFTER_MS + 2000 })
        );
        await userEvent.click(
            within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'End session' })
        );

        await waitFor(() => expect(view.requests.some(({ path }) => path.startsWith('end'))).toBe(true));
        expect(view.requests.filter(({ path }) => path.startsWith('end')).map(({ path }) => path)).toEqual([
            'end session-driving',
        ]);
    }, 15_000);

    it('between trials, holds a follower the leader drives before it leaves, and disarms a waiting takeover', async () => {
        const teleop = getMockedSessionState({
            environment: getMockedSessionEnvironment({ cameras: [] }),
            model: {
                model_id: 'model-a',
                name: 'a',
                backend: 'openvino',
                device: 'auto',
                variant: 'original',
                tasks: [],
            },
            control: { type: 'teleop', hz: 30, grace_s: 3 } as never,
            takeover: { within_deg: 3, since: new Date().toISOString() },
        });
        const view = renderRunPage({ evaluation: evaluationWith({}, false), state: teleop, simulated: true });
        await userEvent.click(await screen.findByRole('button', { name: 'Back' }));

        await waitFor(() => expect(view.session.sent).toContainEqual({ command: 'set_control', control: null }));
        expect(view.session.sent).toContainEqual({ command: 'cancel_takeover' });
        expect(location()).toBe(RUN_PATH);

        act(() => view.session.setState({ ...teleop, control: null, takeover: null }));
        await waitFor(() => expect(location()).not.toBe(RUN_PATH));
    });
});
