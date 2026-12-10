import { describe, expect, it } from '@rstest/core';
import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaEvaluationTrial, SchemaScene, SchemaSessionState } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { apiError } from '../../../test-utils/mocks/mock-api-error';
import {
    getMockedEvaluation,
    getMockedEvaluationTrial,
    getMockedLiveTrial,
    getMockedScene,
} from '../../../test-utils/mocks/mock-evaluation';
import { getMockedSessionEnvironment, getMockedSessionState } from '../../../test-utils/mocks/mock-observation';
import { gate, renderRunPage } from '../../../test-utils/run-page-harness';

const MODELS = [
    { model_id: 'model-a', backend: 'openvino', device: 'auto', variant: 'original' as const, name: 'pi05 SPS (s26c)' },
    {
        model_id: 'model-b',
        backend: 'openvino',
        device: 'auto',
        variant: 'original' as const,
        name: 'pi05 r15+r25 (8k)',
    },
];
const SCENES = [1, 2, 3].map((n) =>
    getMockedScene({ id: `s${n}`, name: `Scene ${n}`, prompt: `Prompt ${n}`, photo: null, start: null })
);
/** Blocked: s1 a b, s2 b a, s3 a b. */
const PLAN: [string, string][] = [
    ['model-a', 's1'],
    ['model-b', 's1'],
    ['model-b', 's2'],
    ['model-a', 's2'],
    ['model-a', 's3'],
    ['model-b', 's3'],
];

const trials = (overrides: Record<number, Partial<SchemaEvaluationTrial>> = {}) =>
    PLAN.map(([model_id, scene_id], index) =>
        getMockedEvaluationTrial({
            index,
            model_id,
            scene_id,
            prompt: `Prompt ${scene_id.slice(1)}`,
            ...overrides[index],
        })
    );

const evaluationWith = (overrides: Record<number, Partial<SchemaEvaluationTrial>> = {}, extra = {}) =>
    getMockedEvaluation({ models: MODELS, scenes: SCENES, trials: trials(overrides), ...extra });

const scored = (result: 'success' | 'fail', extra: Partial<SchemaEvaluationTrial> = {}) => ({
    status: 'scored' as const,
    result,
    attempt: 1,
    started_at: '2026-12-08T09:14:00Z',
    ended_at: '2026-12-08T09:14:29Z',
    ...extra,
});

const loaded = (model_id: string, resolved_device: string | null = 'GPU', extra: Partial<SchemaSessionState> = {}) =>
    getMockedSessionState({
        environment: getMockedSessionEnvironment({ name: 'reBot desk twin (sim)', cameras: [] }),
        model: {
            model_id,
            name: model_id,
            backend: 'openvino',
            device: 'auto',
            variant: 'original',
            tasks: [],
            resolved_device,
        },
        ...extra,
    });

const start = () => screen.findByRole('button', { name: /^Start trial/ });

describe('Run page', () => {
    it('names the exact model, format and device on the Ready line: the device the worker reported, else the one asked for', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(), state: loaded('model-a', 'GPU'), simulated: true });
        expect(await screen.findByTestId('ready-line')).toHaveTextContent('pi05 SPS (s26c) · OpenVINO · GPU');

        act(() => view.session.setState(loaded('model-a', null)));
        await waitFor(() =>
            expect(screen.getByTestId('ready-line')).toHaveTextContent('pi05 SPS (s26c) · OpenVINO · Auto')
        );
    });

    it('shows Starting… and 0:00 until Start answers, then counts from the acknowledged start', async () => {
        const held = gate();
        const view = renderRunPage({
            evaluation: evaluationWith(),
            state: loaded('model-a'),
            simulated: true,
            answers: {
                start: async (trial) => {
                    await held.promise;
                    return HttpResponse.json({
                        ...trial,
                        started_at: new Date(Date.now() - 5000).toISOString(),
                    } as never);
                },
            },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await waitFor(async () => expect(await start()).toBeEnabled());
        await userEvent.click(await start());

        expect(await screen.findByText('Starting…')).toBeInTheDocument();
        expect(screen.getByLabelText('Trial clock')).toHaveTextContent('0:00');

        const startedAt = new Date(Date.now() - 5000).toISOString();
        await view.setEvaluation(
            evaluationWith(
                { 0: { status: 'running', attempt: 1, started_at: startedAt } },
                { live: getMockedLiveTrial({ index: 0, phase: 'running', control_acked_at: startedAt }) }
            )
        );
        await act(async () => held.release());
        await waitFor(() => expect(screen.getByLabelText('Trial clock')).toHaveTextContent(/^0:0[5-9]/));
        expect(screen.getAllByLabelText('Trial clock')).toHaveLength(1);
    });

    it('goes back to Ready when Start fails, the trial unscored', async () => {
        renderRunPage({
            evaluation: evaluationWith(),
            state: loaded('model-a'),
            simulated: true,
            answers: { start: () => apiError(409, 'start_failed', 'The control did not load', { half: 'control' }) },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await start());

        expect(await screen.findByRole('alert')).toHaveTextContent('The control did not load');
        expect(await start()).toBeInTheDocument();
        expect(screen.getByRole('heading', { name: 'Prepare trial 01' })).toBeInTheDocument();
    });

    it('shows the recording dot only while the session records', async () => {
        const camera = { camera_id: 'cam-1', key: 'overview', name: 'overview', width: 640, height: 480 };
        const recording = (is_recording: boolean) =>
            loaded('model-a', 'GPU', {
                environment: getMockedSessionEnvironment({ cameras: [camera] }),
                dataset: { dataset_id: 'd', name: 'd', fps: 30, fps_fixed: false, is_recording, episodes_recorded: 0 },
            });
        const view = renderRunPage({ evaluation: evaluationWith(), state: recording(false), simulated: true });
        await start();
        expect(screen.queryByTestId('recording')).not.toBeInTheDocument();

        act(() => view.session.setState(recording(true)));
        expect(await screen.findByTestId('recording')).toBeInTheDocument();
    });

    it('offers Edit and Note only on an editable trial', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith({ 0: scored('success', { editable: true }) }),
            state: loaded('model-b'),
            simulated: true,
        });
        const bar = await screen.findByTestId('saved-bar');
        expect(bar).toHaveTextContent('01 saved · Success · 0:29');
        expect(within(bar).getByRole('button', { name: /Edit/ })).toBeInTheDocument();
        expect(within(bar).getByRole('button', { name: 'Note' })).toBeInTheDocument();

        await view.setEvaluation(evaluationWith({ 0: scored('success', { editable: false }) }));
        await waitFor(() => expect(within(screen.getByTestId('saved-bar')).queryByRole('button')).toBeNull());
    });

    it('clears every check when Skip its trials moves on, and never resumes on a skipped trial', async () => {
        const done = { 0: scored('success'), 1: scored('fail'), 2: scored('success') };
        renderRunPage({
            evaluation: evaluationWith(done),
            state: loaded('model-b'),
            simulated: true,
            answers: {
                prepare: (index) =>
                    index === 3 ? apiError(409, 'model_load_failed', 'compile failed') : HttpResponse.json({} as never),
            },
        });
        // Trial 04 needs model-a, which does not load; its scene was reset meanwhile.
        expect(await screen.findByTestId('load-failed')).toHaveTextContent('compile failed');
        await userEvent.click(screen.getByRole('button', { name: /Reset/ }));
        expect(await screen.findByText('Scene 2 reset')).toBeInTheDocument();

        await userEvent.click(screen.getByRole('button', { name: 'Skip its trials' }));

        // Trials 04 and 05 (model-a) are skipped: trial 06, model-b, which is loaded. Its scene is not reset yet.
        expect(await screen.findByRole('heading', { name: 'Next: trial 06' })).toBeInTheDocument();
        expect(screen.getByText('Scene 3 not reset')).toBeInTheDocument();
        expect(await start()).toBeDisabled();
        expect(screen.getByTestId('queue-04')).toHaveTextContent('Skipped');
    });

    it('opens the Finish early confirmation from every entry, naming what will not run', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith({ 0: scored('success') }),
            state: loaded('model-b'),
            simulated: true,
        });
        await userEvent.click(await screen.findByRole('button', { name: 'More' }));
        await userEvent.click(await screen.findByRole('menuitem', { name: 'Finish early…' }));

        const dialog = await screen.findByRole('alertdialog');
        expect(dialog).toHaveTextContent('5 trials won’t be run');
        expect(view.requests.some(({ path }) => path === 'patch evaluation')).toBe(false);
        await userEvent.click(within(dialog).getByRole('button', { name: 'Finish' }));
        await waitFor(() =>
            expect(view.requests.at(-1)).toEqual({ path: 'patch evaluation', body: { status: 'finished' } })
        );
    });

    it('reads a model finished early as what ran, never a full fraction', async () => {
        renderRunPage({
            evaluation: evaluationWith(
                { 0: scored('success'), 1: scored('fail') },
                { status: 'finished', finished_early: true }
            ),
            state: loaded('model-b'),
            simulated: true,
        });
        expect(await screen.findByLabelText('1 success · 1 of 3 run')).toBeInTheDocument();
        expect(screen.getByLabelText('0 successes · 1 of 3 run')).toBeInTheDocument();
        expect(screen.queryByLabelText('1/1')).toBeNull();
    });

    it('leaves to the results with Leave, resume later', async () => {
        renderRunPage({ evaluation: evaluationWith(), state: loaded('model-a'), simulated: true });
        await userEvent.click(await screen.findByRole('button', { name: 'More' }));
        await userEvent.click(await screen.findByRole('menuitem', { name: 'Leave, resume later' }));
        expect(await screen.findByRole('heading', { name: 'Results page' })).toBeInTheDocument();
    });

    it('waits quietly while the last save runs when Start answers session_busy, then lets Start go', async () => {
        let busy = true;
        const view = renderRunPage({
            evaluation: evaluationWith({ 0: scored('success') }),
            state: loaded('model-b'),
            simulated: true,
            answers: { start: () => (busy ? apiError(409, 'session_busy', 'Saving the last episode') : undefined) },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await waitFor(async () => expect(await start()).toBeEnabled());
        await userEvent.click(await start());

        await waitFor(async () => expect(await start()).toHaveAttribute('aria-busy', 'true'));
        expect(await start()).toBeDisabled();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        busy = false;
        await waitFor(async () => expect(await start()).toBeEnabled(), { timeout: 4000 });
        expect(view.requests.filter(({ path }) => path === 'start 1')).toHaveLength(1);
    });

    it('ignores S and F while a trial is saving, and takes a 409 trial_stopping quietly', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(
                { 0: { status: 'scored', result: 'success', attempt: 1 } },
                { live: getMockedLiveTrial({ index: 0, attempt: 1, phase: 'saving' }) }
            ),
            state: loaded('model-a'),
            simulated: true,
            answers: { result: () => apiError(409, 'trial_stopping') },
        });
        expect(await screen.findByText(/Saving trial 01/)).toBeInTheDocument();
        await userEvent.keyboard('sf{Escape}');
        expect(view.requests.filter(({ path }) => /^(result|abort)/.test(path))).toEqual([]);

        // The server already stops the trial the page still shows running: the key is answered 409, and nothing shows.
        const startedAt = new Date().toISOString();
        await view.setEvaluation(
            evaluationWith(
                { 0: { status: 'running', attempt: 1, started_at: startedAt } },
                { live: getMockedLiveTrial({ index: 0, attempt: 1, phase: 'running' }) }
            )
        );
        await screen.findByRole('button', { name: /Stop trial/ });
        await userEvent.keyboard('s');
        await waitFor(() => expect(view.requests.some(({ path }) => path === 'result 0')).toBe(true));
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    describe('the scene photo camera', () => {
        const PHOTO = 'c'.repeat(32) + '.jpg';
        const LEFT = 'a'.repeat(32) + '.jpg';
        // As on the OpenArm: both wrist cameras listed before the overhead one.
        const CAMERAS = ['useful_right', 'useful_left', 'overhead'].map((key, n) => ({
            camera_id: `00000000-0000-0000-0000-00000000000${n}`,
            name: key,
            key,
            width: 640,
            height: 480,
        }));
        const withPhoto = (scene: Partial<SchemaScene>) =>
            getMockedEvaluation({
                models: MODELS,
                scenes: [{ ...SCENES[0], photo: PHOTO, ...scene }, SCENES[1], SCENES[2]],
                trials: trials(),
            });
        const cameraState = () =>
            getMockedSessionState({
                environment: getMockedSessionEnvironment({ name: 'OpenArm (real)', cameras: CAMERAS }),
            });

        it("shows the photo's camera large, each camera's frame from the start, and an Align button in each tile's chip", async () => {
            renderRunPage({
                evaluation: withPhoto({
                    photo_camera: 'overhead',
                    camera_photos: { overhead: PHOTO, useful_left: LEFT },
                }),
                state: cameraState(),
            });

            const main = await screen.findByTestId('stage-main');
            expect(main).toHaveTextContent('overhead');
            await waitFor(() => expect(screen.getAllByTestId('camera-alignment-overlay')).toHaveLength(2));
            expect(within(main).getByTestId('camera-alignment-overlay')).toBeInTheDocument();
            expect(within(main).getByRole('button', { name: 'Align overhead' })).toBeInTheDocument();
            const left = screen.getByTestId('camera-tile-useful_left');
            expect(within(left).getByTestId('camera-alignment-overlay')).toBeInTheDocument();
            expect(within(left).getByRole('button', { name: 'Align useful_left' })).toBeInTheDocument();
            const right = screen.getByTestId('camera-tile-useful_right');
            expect(within(right).queryByTestId('camera-alignment-overlay')).not.toBeInTheDocument();
            expect(within(right).queryByRole('button', { name: /^Align/ })).not.toBeInTheDocument();

            // C hides and shows all overlays together.
            await userEvent.keyboard('c');
            await waitFor(() => expect(screen.queryByTestId('camera-alignment-overlay')).not.toBeInTheDocument());
            await userEvent.keyboard('c');
            await waitFor(() => expect(screen.getAllByTestId('camera-alignment-overlay')).toHaveLength(2));

            // Clicking Align opens the shared settings popover (defaults to Edges, changes apply to all cameras).
            await userEvent.click(within(main).getByRole('button', { name: 'Align overhead' }));
            const dialog = await screen.findByRole('dialog');
            expect(within(dialog).getByRole('switch', { name: 'Show overlay' })).toBeChecked();
            expect(within(dialog).getByRole('button', { name: 'Edges' })).toHaveAttribute('aria-pressed', 'true');
            await userEvent.click(within(dialog).getByRole('button', { name: 'Blend' }));
            expect(within(dialog).getByRole('button', { name: 'Blend' })).toHaveAttribute('aria-pressed', 'true');
            await userEvent.click(within(dialog).getByRole('switch', { name: 'Show overlay' }));
            await waitFor(() => expect(screen.queryByTestId('camera-alignment-overlay')).not.toBeInTheDocument());
        });

        it('shows an older photo (no camera kept) on the overhead camera only, not on the first wrist camera', async () => {
            renderRunPage({ evaluation: withPhoto({ photo_camera: null, camera_photos: null }), state: cameraState() });

            const main = await screen.findByTestId('stage-main');
            expect(main).toHaveTextContent('overhead');
            await waitFor(() => expect(within(main).getByTestId('camera-alignment-overlay')).toBeInTheDocument());
            expect(screen.getAllByTestId('camera-alignment-overlay')).toHaveLength(1);
        });
    });

    it('shows a quiet placeholder for a scene without a photo, with no photo label', async () => {
        renderRunPage({ evaluation: evaluationWith(), state: loaded('model-a'), simulated: true });

        const tile = await screen.findByTestId('scene-photo-tile');
        expect(tile).toHaveTextContent('No photo for scene 1');
        expect(within(tile).queryByText(/Scene 1 photo/)).not.toBeInTheDocument();
    });

    it('says on the reset step why a reset failed, once, without a toast', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(), state: loaded('model-a'), simulated: true });
        server.use(
            http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/reset-scene', () =>
                apiError(409, 'scene_reset_refused', 'The follower is not held')
            )
        );
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));

        const step = await screen.findByTestId('scene-step');
        expect(await within(step).findByRole('alert')).toHaveTextContent('The follower is not held');
        expect(step).toHaveAttribute('data-state', 'bad');
        expect(await start()).toBeDisabled();
        expect(view.requests.some(({ path }) => path.startsWith('start'))).toBe(false);
    });

    it.each(['start_expired', 'start_cancelled'])(
        'takes a Start answered %s back to Ready, unscored, quietly',
        async (code) => {
            renderRunPage({
                evaluation: evaluationWith(),
                state: loaded('model-a'),
                simulated: true,
                answers: { start: () => apiError(409, code) },
            });
            await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
            await userEvent.click(await start());

            expect(await screen.findByRole('heading', { name: 'Prepare trial 01' })).toBeInTheDocument();
            await waitFor(async () => expect(await start()).toBeEnabled());
            expect(screen.queryByRole('alert')).not.toBeInTheDocument();
        }
    );

    it('holds Start after follower_stale until Reconnect', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(),
            state: loaded('model-a'),
            simulated: true,
            answers: { start: () => apiError(409, 'follower_stale', 'No fresh reading') },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await start());

        const stale = await screen.findByTestId('follower-stale');
        expect(await start()).toBeDisabled();
        await userEvent.click(within(stale).getByRole('button', { name: /Reconnect/ }));
        expect(view.session.sent).toContainEqual({ command: 'reload_environment' });
        await waitFor(async () => expect(await start()).toBeEnabled());
    });

    it.each(['environment_mismatch', 'model_not_ready'])(
        'says the robot changed on %s, prepares the trial again at once, and starts on the new token',
        async (code) => {
            let refusals = 0;
            const view = renderRunPage({
                evaluation: evaluationWith(),
                state: loaded('model-a'),
                simulated: true,
                answers: {
                    start: () => (refusals++ === 0 ? apiError(409, code) : undefined),
                    prepare: (index) =>
                        HttpResponse.json({
                            trial: getMockedEvaluationTrial({ index }),
                            model: loaded('model-a').model,
                            prepare_token: `token-${view.requests.filter(({ path }) => path === 'prepare 0').length}`,
                        } as never),
                },
            });
            await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
            // Every trial in hand is prepared, model loaded or not: Start needs its token.
            await waitFor(() => expect(view.requests.filter(({ path }) => path === 'prepare 0')).toHaveLength(1));
            await userEvent.click(await start());

            expect(await screen.findByRole('alert')).toHaveTextContent(
                'The robot changed since this trial was prepared'
            );
            expect(screen.getByRole('heading', { name: 'Prepare trial 01' })).toBeInTheDocument();
            await waitFor(() => expect(view.requests.filter(({ path }) => path === 'prepare 0')).toHaveLength(2));
            await waitFor(async () => expect(await start()).toBeEnabled());
            await userEvent.click(await start());
            await waitFor(() => expect(view.requests.filter(({ path }) => path === 'start 0')).toHaveLength(2));
            const [first, second] = view.requests
                .filter(({ path }) => path === 'start 0')
                .map(({ body }) => body as { prepare_token: string; request_id: string });
            expect(first.prepare_token).toBe('token-1');
            expect(second.prepare_token).toBe('token-2');
            // A retry is a new Start: a new request id.
            expect(second.request_id).not.toBe(first.request_id);
        }
    );

    it('says so on the model step when another session still has the recording (recording_in_use)', async () => {
        renderRunPage({
            evaluation: evaluationWith(),
            state: loaded('model-a'),
            simulated: true,
            answers: { prepare: () => apiError(409, 'recording_in_use', 'Recording busy') },
        });
        expect(await screen.findByTestId('load-failed')).toHaveTextContent(
            'The recording is still open in another session'
        );
    });

    it('says on the reset step that the arm could not be released (release_failed)', async () => {
        renderRunPage({ evaluation: evaluationWith(), state: loaded('model-a'), simulated: true });
        server.use(
            http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/reset-scene', () =>
                apiError(409, 'release_failed', 'The held arm could not be released')
            )
        );
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));

        expect(await within(await screen.findByTestId('scene-step')).findByRole('alert')).toHaveTextContent(
            'The held arm could not be released'
        );
    });

    it('offers only End session when a timed-out Start left its episode open (episode_open)', async () => {
        renderRunPage({
            evaluation: evaluationWith(),
            state: loaded('model-a'),
            simulated: true,
            answers: { start: () => apiError(409, 'episode_open') },
        });
        await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
        await userEvent.click(await start());

        const alert = await screen.findByRole('alert');
        expect(alert).toHaveTextContent('Its recording is still open · end the session');
        expect(within(alert).getByRole('button', { name: 'End session…' })).toBeInTheDocument();
        expect(await start()).toBeDisabled();
        expect(screen.queryByRole('button', { name: /Retry/ })).toBeNull();
    });
});
