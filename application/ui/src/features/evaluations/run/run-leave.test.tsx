import { afterEach, describe, expect, it, rs } from '@rstest/core';
import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { SchemaEvaluationTrial } from '../../../api/openapi-spec';
import { apiError } from '../../../test-utils/mocks/mock-api-error';
import {
    getMockedEvaluation,
    getMockedEvaluationTrial,
    getMockedLiveTrial,
    getMockedScene,
} from '../../../test-utils/mocks/mock-evaluation';
import { getMockedSessionEnvironment, getMockedSessionState } from '../../../test-utils/mocks/mock-observation';
import { defaultAck, gate, renderRunPage } from '../../../test-utils/run-page-harness';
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

/** A scored trial whose stop the follower confirmed at ``held_at``. */
const SCORED = (held_at: string): Partial<SchemaEvaluationTrial> => ({
    status: 'scored',
    result: 'success',
    attempt: 1,
    held_at,
});

/** Between trials, the leader drives the follower and a takeover is armed. */
const teleopState = () =>
    getMockedSessionState({
        environment: getMockedSessionEnvironment({ cameras: [] }),
        model: { model_id: 'model-a', name: 'a', backend: 'openvino', device: 'auto', variant: 'original', tasks: [] },
        control: { type: 'teleop', hz: 30, grace_s: 3 } as never,
        takeover: { within_deg: 3, since: new Date().toISOString() },
    });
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

    it('says Arm state unknown when the session is gone, and leaves once the server ends the trial', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(RUNNING, true), state: state(false), simulated: true });
        await userEvent.click(await screen.findByRole('button', { name: 'Back' }));

        expect(await screen.findAllByText('Arm state unknown')).not.toHaveLength(0);
        expect(location()).toBe(RUN_PATH);

        await view.setEvaluation(evaluationWith({ status: 'stopped', attempt: 1, ended_by: 'session_closed' }, false));
        await waitFor(() => expect(location()).not.toBe(RUN_PATH));
    });

    it('shows Stop after a reload during a running trial, never Prepare trial', async () => {
        renderRunPage({ evaluation: evaluationWith(RUNNING, true), state: state(), simulated: true });

        expect(await screen.findByRole('button', { name: /Stop trial/ })).toBeInTheDocument();
        expect(screen.queryByRole('heading', { name: /Prepare trial/ })).not.toBeInTheDocument();
    });

    it.each(['hold_unconfirmed', 'teardown_unconfirmed'])(
        'stays on Stopping… when the stop answers 409 %s, and offers End session',
        async (code) => {
            const view = renderRunPage({
                evaluation: evaluationWith(RUNNING, true),
                state: state(),
                simulated: true,
                answers: { result: () => apiError(409, code, 'The arm did not confirm it holds') },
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
        },
        15_000
    );

    it('stops a trial during Starting… at once: the stop wins, and the cancelled Start is back to Ready, quietly', async () => {
        const held = gate();
        let cancelled = false;
        const view = renderRunPage({
            evaluation: evaluationWith({ status: 'pending', attempt: 0 }, false),
            state: state(),
            simulated: true,
            answers: {
                start: async () => {
                    await held.promise;
                    return cancelled ? apiError(409, 'start_cancelled', 'Stopped before it started') : undefined;
                },
            },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await screen.findByRole('button', { name: /^Start trial 01/ }));
        expect(await screen.findByText('Starting…')).toBeInTheDocument();

        await userEvent.keyboard('{Escape}');
        // Sent at once, naming this page's Start by the id it made before sending it: the server cancels the Start.
        const startBody = view.requests.find(({ path }) => path === 'start 0')?.body as { request_id: string };
        expect(startBody.request_id).toMatch(/^[A-Za-z0-9_-]{8,48}$/);
        await waitFor(() =>
            expect(view.requests.find(({ path }) => path === 'abort 0')?.body).toEqual({
                request_id: startBody.request_id,
                session_id: 'session-1',
            })
        );
        cancelled = true;
        await act(async () => held.release());

        expect(await screen.findByRole('heading', { name: 'Prepare trial 01' })).toBeInTheDocument();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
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

    it('between trials, leaves only on the release_and_hold receipt, never on dropping the control', async () => {
        const receipt = gate();
        const view = renderRunPage({
            evaluation: evaluationWith(SCORED('2026-12-08T10:00:00Z'), false),
            state: teleopState(),
            simulated: true,
            ackCommand: async (command) =>
                command.command === 'release_and_hold'
                    ? (await receipt.promise, { ...defaultAck(command) })
                    : defaultAck(command),
        });
        await userEvent.click(await screen.findByRole('button', { name: 'Back' }));

        await waitFor(() => expect(view.session.sent).toContainEqual({ command: 'release_and_hold' }));
        // One operation disarms the takeover and takes the arm from the leader: nothing else is sent for it.
        expect(
            view.session.sent.filter(({ command }) => command === 'set_control' || command === 'cancel_takeover')
        ).toEqual([]);
        act(() => view.session.setState({ ...teleopState(), control: null, takeover: null }));
        await new Promise((resolve) => setTimeout(resolve, 300));
        expect(location()).toBe(RUN_PATH);
        expect(screen.getByText('Leaving once the arm is held')).toBeInTheDocument();

        await act(async () => receipt.release());
        await waitFor(() => expect(location()).not.toBe(RUN_PATH));
    });

    it('stays when the session cannot confirm the hold (hold_unconfirmed), and offers End session at once', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(SCORED('2026-12-08T10:00:00Z'), false),
            state: teleopState(),
            simulated: true,
            ackCommand: (command) =>
                command.command === 'release_and_hold'
                    ? {
                          type: 'ack',
                          request_id: 'r',
                          ok: false,
                          error: { message: 'The arm did not confirm it holds', error_code: 'hold_unconfirmed' },
                      }
                    : defaultAck(command),
        });
        await userEvent.click(await screen.findByRole('button', { name: 'Back' }));

        await userEvent.click(await screen.findByRole('button', { name: 'End session…' }));
        expect(location()).toBe(RUN_PATH);
        expect(screen.getByText('Arm not confirmed held')).toBeInTheDocument();
        await userEvent.click(
            within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'End session' })
        );
        await waitFor(() => expect(location()).toBe('/projects/project-1/evaluations/evaluation-1'));
        expect(view.requests.filter(({ path }) => path.startsWith('end'))).toHaveLength(1);
    });

    it('holds every link at rest until the receipt, a finished evaluation too', async () => {
        const receipt = gate();
        const finished = getMockedEvaluation({
            models: MODELS,
            scenes: SCENES,
            status: 'finished',
            trials: [getMockedEvaluationTrial({ index: 0, scene_id: 's1', ...SCORED('2026-12-08T10:00:00Z') })],
            live: null,
        });
        const view = renderRunPage({
            evaluation: finished,
            state: teleopState(),
            simulated: true,
            ackCommand: async (command) =>
                command.command === 'release_and_hold'
                    ? (await receipt.promise, { ...defaultAck(command) })
                    : defaultAck(command),
        });
        // Open results goes through the app's router like this link (the test providers have no Spectrum router).
        expect(await screen.findByText('Open results')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('link', { name: 'Go to models' }));

        await waitFor(() => expect(view.session.sent).toContainEqual({ command: 'release_and_hold' }));
        expect(location()).toBe(RUN_PATH);
        await act(async () => receipt.release());
        await waitFor(() => expect(location()).toBe('/projects/project-1/models'));
    });

    it('holds the arm before Finish early, and finishes nothing when the hold is not confirmed', async () => {
        let held = false;
        const view = renderRunPage({
            evaluation: evaluationWith(SCORED('2026-12-08T10:00:00Z'), false),
            state: teleopState(),
            simulated: true,
            ackCommand: (command) =>
                command.command === 'release_and_hold' && !held
                    ? {
                          type: 'ack',
                          request_id: 'r',
                          ok: false,
                          error: { message: 'No', error_code: 'hold_unconfirmed' },
                      }
                    : defaultAck(command),
        });
        const finishEarly = async () => {
            await userEvent.click(await screen.findByRole('button', { name: 'More' }));
            await userEvent.click(await screen.findByRole('menuitem', { name: 'Finish early…' }));
            await userEvent.click(
                within(await screen.findByRole('alertdialog')).getByRole('button', { name: /Finish/ })
            );
        };
        await finishEarly();
        await waitFor(() => expect(view.session.sent).toContainEqual({ command: 'release_and_hold' }));
        expect(await screen.findByText('Arm not confirmed held')).toBeInTheDocument();
        expect(view.requests.some(({ path }) => path === 'patch evaluation')).toBe(false);

        held = true;
        await finishEarly();
        await waitFor(() => expect(view.requests.some(({ path }) => path === 'patch evaluation')).toBe(true));
    });

    it('keeps a lost session between trials unknown: Back waits for End of the session that drove the arm', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(SCORED('2026-12-08T10:00:00Z'), false),
            state: teleopState(),
            simulated: true,
        });
        expect(await screen.findByRole('button', { name: 'Back' })).toBeInTheDocument();
        // The socket drops: the leader drove the arm a moment ago, and the server may still be tearing down.
        act(() => view.session.setState(null));
        expect(await screen.findAllByText('Arm state unknown')).not.toHaveLength(0);

        await userEvent.click(screen.getByRole('button', { name: 'Back' }));
        await new Promise((resolve) => setTimeout(resolve, 300));
        expect(location()).toBe(RUN_PATH);
        expect(view.session.sent.some(({ command }) => command === 'release_and_hold')).toBe(false);

        await userEvent.click(await screen.findByRole('button', { name: 'End session…' }));
        await userEvent.click(
            within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'End session' })
        );
        // The session that drove the arm is the one ended.
        await waitFor(() => expect(view.requests.map(({ path }) => path)).toContain('end session-1'));
        await waitFor(() => expect(location()).toBe('/projects/project-1/evaluations/evaluation-1'));
    });

    it('takes a reconnected session back only on its own hold receipt', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(SCORED('2026-12-08T10:00:00Z'), false),
            state: teleopState(),
            simulated: true,
        });
        expect(await screen.findByRole('button', { name: 'Back' })).toBeInTheDocument();
        act(() => view.session.setState(null));
        act(() => view.session.setState({ ...teleopState(), control: null, takeover: null }));

        await userEvent.click(screen.getByRole('button', { name: 'Back' }));
        await waitFor(() => expect(view.session.sent).toContainEqual({ command: 'release_and_hold' }));
        await waitFor(() => expect(location()).not.toBe(RUN_PATH));
    });

    it('Esc after a refused Start names the trial another session started, not the old Start id', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith({ status: 'pending', attempt: 0 }, false),
            state: state(),
            simulated: true,
            answers: { start: () => apiError(409, 'start_failed', 'Did not start') },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await screen.findByRole('button', { name: /^Start trial 01/ }));
        expect(await screen.findByText(/Did not start/)).toBeInTheDocument();

        // Another session starts the same trial.
        await view.setEvaluation(
            getMockedEvaluation({
                ...evaluationWith(RUNNING, false),
                live: getMockedLiveTrial({ index: 0, phase: 'running', attempt: 1, session_id: 'session-2' }),
            })
        );
        await userEvent.click(await screen.findByRole('button', { name: /Stop trial/ }));
        await waitFor(() =>
            expect(view.requests.find(({ path }) => path === 'abort 0')?.body).toEqual({
                attempt: 1,
                session_id: 'session-2',
            })
        );
    });

    it('Stay after an unconfirmed hold resumes control on the server, and Start comes back', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(SCORED('2026-12-08T10:00:00Z'), false),
            state: { ...teleopState(), control: null, takeover: null },
            simulated: true,
            ackCommand: (command) =>
                command.command === 'release_and_hold'
                    ? {
                          type: 'ack',
                          request_id: 'r',
                          ok: false,
                          error: { message: 'No', error_code: 'hold_unconfirmed' },
                      }
                    : defaultAck(command),
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(screen.getByRole('button', { name: 'Back' }));
        await userEvent.click(await screen.findByRole('button', { name: 'Stay' }));

        expect(view.session.sent).toContainEqual({ command: 'resume_control' });
        await waitFor(async () => expect(await screen.findByRole('button', { name: /^Start trial 02/ })).toBeEnabled());
    });

    it("keeps Start off while the server's session departs, until Resume", async () => {
        const departed = { ...teleopState(), control: null, takeover: null, departing: true };
        const view = renderRunPage({
            evaluation: evaluationWith(SCORED('2026-12-08T10:00:00Z'), false),
            state: departed,
            simulated: true,
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        expect(await screen.findByRole('button', { name: /^Start trial 02/ })).toBeDisabled();

        await userEvent.click(screen.getByRole('button', { name: 'Resume' }));
        expect(view.session.sent).toContainEqual({ command: 'resume_control' });
        act(() => view.session.setState({ ...departed, departing: false }));
        await waitFor(async () => expect(await screen.findByRole('button', { name: /^Start trial 02/ })).toBeEnabled());
    });

    it('takes a Start refused with session_departing quietly', async () => {
        renderRunPage({
            evaluation: evaluationWith({ status: 'pending', attempt: 0 }, false),
            state: state(),
            simulated: true,
            answers: { start: () => apiError(409, 'session_departing', 'The session is departing') },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await screen.findByRole('button', { name: /^Start trial 01/ }));
        expect(await screen.findByRole('heading', { name: 'Prepare trial 01' })).toBeInTheDocument();
        await new Promise((resolve) => setTimeout(resolve, 200));
        expect(screen.queryByRole('alert')).toBeNull();
    });

    it('on start_mismatch, reads live again and stops the trial the server names', async () => {
        const held = gate();
        let aborts = 0;
        const view = renderRunPage({
            evaluation: evaluationWith({ status: 'pending', attempt: 0 }, false),
            state: state(),
            simulated: true,
            answers: {
                start: async () => {
                    await held.promise;
                    return apiError(409, 'start_cancelled');
                },
                abort: () => {
                    aborts += 1;
                    if (aborts > 1) {
                        return undefined;
                    }
                    // Another session's Start runs this trial: our id is not it.
                    view.serve(
                        getMockedEvaluation({
                            ...evaluationWith(RUNNING, false),
                            live: getMockedLiveTrial({
                                index: 0,
                                phase: 'running',
                                attempt: 1,
                                session_id: 'session-2',
                            }),
                        })
                    );
                    return apiError(409, 'start_mismatch');
                },
            },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await screen.findByRole('button', { name: /^Start trial 01/ }));
        expect(await screen.findByText('Starting…')).toBeInTheDocument();
        await userEvent.keyboard('{Escape}');

        await waitFor(() => expect(aborts).toBe(2));
        expect(view.requests.filter(({ path }) => path === 'abort 0').map(({ body }) => body)).toEqual([
            { request_id: expect.any(String), session_id: 'session-1' },
            { attempt: 1, session_id: 'session-2' },
        ]);
        await act(async () => held.release());
    });
});
