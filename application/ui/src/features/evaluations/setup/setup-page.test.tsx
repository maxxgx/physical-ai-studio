import { beforeEach, describe, expect, it } from '@rstest/core';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { Route, Routes, useLocation } from 'react-router';

import { SchemaEvaluationDraft, SchemaEvaluationDraftBody } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { apiError } from '../../../test-utils/mocks/mock-api-error';
import { draftFromPut, getMockedDraft, getMockedDraftBody } from '../../../test-utils/mocks/mock-draft';
import { getMockedEvaluation, getMockedScene, getMockedSceneSet } from '../../../test-utils/mocks/mock-evaluation';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { render } from '../../../test-utils/render';
import { newEvaluationUrl } from '../urls';
import { SetupPage } from './setup-page';
import { AUTOSAVE_MS } from './use-evaluation-draft';

const PROJECT = 'project-1';
const MODELS = [
    getMockedModel({ id: 'model-a', name: 'pi05 SPS (s26c)', available_backends: ['openvino'] }),
    getMockedModel({ id: 'model-b', name: 'pi05 r15+r25 (8k)', available_backends: ['openvino'] }),
    getMockedModel({ id: 'model-c', name: 'sim_r25', available_backends: ['openvino'] }),
    getMockedModel({ id: 'hf r15+r25 (8k),b', name: 'odd id', available_backends: ['openvino'] }),
];
const SETS = [
    getMockedSceneSet({
        id: 'set-1',
        name: 'Desk twin · held-out seeds',
        scenes: [1, 2, 3].map((n) => getMockedScene({ id: `s${n}`, name: `Scene ${n}`, prompt: `Prompt ${n}` })),
    }),
    getMockedSceneSet({
        id: 'set-10',
        name: 'Ten scenes',
        scenes: Array.from({ length: 10 }, (_, n) => getMockedScene({ id: `t${n}`, name: `T${n}` })),
    }),
];
const ROBOTS = [
    { id: 'env-sim', name: 'reBot desk twin (sim)', robots: [], cameras: [] },
    { id: 'env-real', name: 'reBot desk (real)', robots: [], cameras: [] },
];

let puts: { id: string; body: SchemaEvaluationDraftBody }[] = [];
let starts: string[] = [];
let startBodies: { body_hash: string }[] = [];
let saved: Record<string, SchemaEvaluationDraft> = {};

const Location = () => {
    const location = useLocation();
    return <span data-testid='location'>{`${location.pathname}${location.search}`}</span>;
};

const renderSetup = (route: string, state?: unknown) =>
    render(
        <>
            <Routes>
                <Route path='evaluations/new' element={<SetupPage />} />
                <Route path='evaluations/:evaluation_id/run' element={<h1>Run page</h1>} />
            </Routes>
            <Location />
        </>,
        { route: state === undefined ? route : route, path: '/projects/:project_id/*' }
    );

const lastPut = () => puts.at(-1);

beforeEach(() => {
    puts = [];
    starts = [];
    startBodies = [];
    saved = {};
    server.use(
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json(MODELS)),
        http.get('/api/projects/{project_id}/scene-sets', () => HttpResponse.json(SETS)),
        http.get('/api/projects/{project_id}/environments', () => HttpResponse.json(ROBOTS as never)),
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json([])),
        http.get('/api/projects/{project_id}/evaluation-drafts/{draft_id}', ({ params }) =>
            saved[params.draft_id] ? HttpResponse.json(saved[params.draft_id]) : apiError(404, 'not_found')
        ),
        http.put('/api/projects/{project_id}/evaluation-drafts/{draft_id}', async ({ params, request }) => {
            const body = (await request.json()) as SchemaEvaluationDraftBody;
            puts.push({ id: String(params.draft_id), body });
            saved[params.draft_id] = draftFromPut(String(params.draft_id), body);
            return HttpResponse.json(saved[params.draft_id]);
        }),
        http.post('/api/projects/{project_id}/evaluation-drafts/{draft_id}/start', async ({ params, request }) => {
            starts.push(String(params.draft_id));
            startBodies.push((await request.json()) as { body_hash: string });
            return HttpResponse.json(getMockedEvaluation({ id: 'evaluation-new' }), { status: 201 });
        })
    );
});

const pick = async (label: string | RegExp, option: string | RegExp) => {
    await userEvent.click(await screen.findByRole('button', { name: label }));
    await userEvent.click(await screen.findByRole('option', { name: option }));
};

/** Every change is saved after a quiet spell; wait it out so the next PUT is the next change's. */
const settle = () => new Promise((resolve) => setTimeout(resolve, AUTOSAVE_MS + 150));

describe('SetupPage', () => {
    it('takes a draft id at once, seeds the models in pick order, and keeps ids with + and spaces', async () => {
        renderSetup(newEvaluationUrl(PROJECT, { modelIds: ['model-b', 'hf r15+r25 (8k),b', 'model-a'] }));

        await waitFor(() => expect(lastPut()).toBeDefined(), { timeout: 3000 });
        expect(lastPut()?.body.models?.map(({ model_id }) => model_id)).toEqual([
            'model-b',
            'hf r15+r25 (8k),b',
            'model-a',
        ]);
        expect(screen.getByTestId('location').textContent).toContain(`draft=${lastPut()?.id}`);
        expect(screen.getByTestId('location').textContent).not.toContain('models=');
    });

    it('saves after a quiet spell, once for changes made together', async () => {
        renderSetup(newEvaluationUrl(PROJECT, { modelIds: ['model-a'] }));
        const more = await screen.findByRole('button', { name: 'More trials per scene' });
        // The new draft's own first save, then three presses together (as fast as a person taps).
        await waitFor(() => expect(puts).toHaveLength(1), { timeout: 3000 });
        await settle();
        fireEvent.click(more);
        fireEvent.click(more);
        fireEvent.click(more);

        await waitFor(() => expect(puts).toHaveLength(2), { timeout: 3000 });
        await settle();
        expect(puts).toHaveLength(2);
        expect(lastPut()?.body.trials_per_scene).toBe(4);
    });

    it('shows a problem the server finds beside its field', async () => {
        server.use(
            http.put('/api/projects/{project_id}/evaluation-drafts/{draft_id}', async ({ params, request }) => {
                const body = (await request.json()) as SchemaEvaluationDraftBody;
                puts.push({ id: String(params.draft_id), body });
                return HttpResponse.json(
                    draftFromPut(String(params.draft_id), body, {
                        problems: [
                            { field: 'labels[0].key', code: 'label_key_duplicate', message: 'W is the Dropped key' },
                            { field: 'environment_id', code: 'environment_not_found', message: 'That robot is gone' },
                        ],
                    })
                );
            })
        );
        saved['draft-1'] = getMockedDraft({
            body: getMockedDraftBody({ labels: [{ name: 'Wrong box', key: 'w', color: null }] }),
        });

        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-1' }));
        await userEvent.click(await screen.findByRole('button', { name: 'More trials per scene' }));

        const labels = screen.getByRole('region', { name: 'Labels' });
        expect(await within(labels).findByText('W is the Dropped key')).toBeInTheDocument();
        expect(within(labels).getByRole('button', { name: 'Edit Wrong box' })).toHaveAttribute('data-problem', 'true');
        expect(
            within(screen.getByRole('region', { name: 'Environment' })).getByText('That robot is gone')
        ).toBeInTheDocument();
    });

    it('never changes the robot by itself: only the Robot picker does', async () => {
        renderSetup(newEvaluationUrl(PROJECT, { modelIds: ['model-a', 'model-b'] }));
        await waitFor(() => expect(lastPut()).toBeDefined(), { timeout: 3000 });

        await pick(/Scene set/, 'Desk twin · held-out seeds');
        await userEvent.click(screen.getByRole('button', { name: 'Remove pi05 r15+r25 (8k)' }));
        await pick(/Add model/, /^sim_r25/);
        await settle();
        expect(puts.every(({ body }) => body.environment_id === null)).toBe(true);

        await pick(/Robot/, 'reBot desk (real)');
        await settle();
        expect(lastPut()?.body.environment_id).toBe('env-real');

        await pick(/Scene set/, 'Ten scenes');
        await userEvent.click(screen.getByRole('button', { name: 'Remove sim_r25' }));
        await settle();
        expect(lastPut()?.body.environment_id).toBe('env-real');
        expect(lastPut()?.body.scenes).toEqual({ source: 'set', scene_set_id: 'set-10' });
    });

    it('applies the device to every model, including ones added later', async () => {
        renderSetup(newEvaluationUrl(PROJECT, { modelIds: ['model-a'] }));
        await pick(/Device/, 'GPU');
        await pick(/Add model/, /^sim_r25/);
        await settle();

        expect(lastPut()?.body.device).toBe('GPU');
        expect(lastPut()?.body.models?.map(({ device }) => device)).toEqual([null, null]);
    });

    it('shows Mixed for a copied run whose models ran on different devices', async () => {
        saved['draft-clone'] = getMockedDraft({
            id: 'draft-clone',
            body: getMockedDraftBody({
                device: 'auto',
                models: [
                    { model_id: 'model-a', backend: 'openvino', variant: 'original', device: 'CPU' },
                    { model_id: 'model-b', backend: 'openvino', variant: 'original', device: 'GPU' },
                ],
            }),
        });
        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-clone' }));

        expect(await screen.findByRole('button', { name: /Mixed/ })).toBeInTheDocument();
    });

    it('starts one evaluation however fast Start is pressed, and opens its run', async () => {
        saved['draft-ready'] = getMockedDraft({
            id: 'draft-ready',
            body: getMockedDraftBody({
                models: [{ model_id: 'model-a', backend: 'openvino', variant: 'original', device: null }],
                scenes: { source: 'set', scene_set_id: 'set-1' },
                environment_id: 'env-sim',
            }),
        });
        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-ready' }));
        const start = await screen.findByRole('button', { name: 'Start evaluation' });
        await waitFor(() => expect(start).toBeEnabled());

        fireEvent.click(start);
        fireEvent.click(start);
        await userEvent.dblClick(start);

        expect(await screen.findByRole('heading', { name: 'Run page' })).toBeInTheDocument();
        expect(starts).toEqual(['draft-ready']);
        // Start names the save it saw acknowledged.
        expect(startBodies).toEqual([{ body_hash: saved['draft-ready'].body_hash }]);
        expect(screen.getByTestId('location').textContent).toBe(`/projects/${PROJECT}/evaluations/evaluation-new/run`);
    });

    it('shows a submitted draft as text only, and Duplicate opens a copy under a new id', async () => {
        const body = getMockedDraftBody({
            models: [{ model_id: 'model-a', backend: 'openvino', variant: 'original', device: null }],
            scenes: { source: 'set', scene_set_id: 'set-1' },
            environment_id: 'env-sim',
            labels: [{ name: 'Dropped', key: 'x', color: null }],
        });
        saved['draft-used'] = getMockedDraft({ id: 'draft-used', body, submitted_evaluation_id: 'evaluation-1' });
        server.use(
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () =>
                HttpResponse.json(getMockedEvaluation({ started_at: '2026-12-08T09:14:00Z' }))
            )
        );
        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-used' }));

        expect(await screen.findByText(/Started as/)).toBeInTheDocument();
        for (const role of ['textbox', 'combobox', 'radio', 'spinbutton', 'listbox'] as const) {
            expect(screen.queryAllByRole(role)).toHaveLength(0);
        }
        const actions = screen.getAllByRole('button').filter((button) => button.closest('nav') === null);
        expect(actions.map((button) => button.textContent)).toEqual(['Open', 'Duplicate']);
        await userEvent.keyboard('{Enter}');
        await userEvent.tab();
        await userEvent.keyboard('{Enter}');
        await userEvent.keyboard('{Escape}');
        await settle();
        expect(puts).toHaveLength(0);

        await userEvent.click(await screen.findByRole('button', { name: 'Duplicate' }));
        await waitFor(() => expect(puts).toHaveLength(1));
        expect(puts[0].id).not.toBe('draft-used');
        expect(puts[0].body).toEqual(body);
        await waitFor(() => expect(screen.getByTestId('location').textContent).toContain(`draft=${puts[0].id}`));
    });

    it('shows a draft whose evaluation was deleted as already used (draft_consumed), with Duplicate only', async () => {
        const body = getMockedDraftBody({
            models: [{ model_id: 'model-a', backend: 'openvino', variant: 'original', device: null }],
            scenes: { source: 'set', scene_set_id: 'set-1' },
            environment_id: 'env-sim',
        });
        saved['draft-gone'] = getMockedDraft({ id: 'draft-gone', body });
        server.use(
            http.post('/api/projects/{project_id}/evaluation-drafts/{draft_id}/start', () =>
                apiError(409, 'draft_consumed', 'This draft was used by an evaluation since deleted')
            )
        );
        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-gone' }));
        const start = await screen.findByRole('button', { name: 'Start evaluation' });
        await waitFor(() => expect(start).toBeEnabled());
        await userEvent.click(start);

        expect(await screen.findByText('Already used')).toBeInTheDocument();
        expect(screen.queryAllByRole('combobox')).toHaveLength(0);
        const actions = screen.getAllByRole('button').filter((button) => button.closest('nav') === null);
        expect(actions.map((button) => button.textContent)).toEqual(['Duplicate']);
        await settle();
        const before = puts.length;

        await userEvent.click(screen.getByRole('button', { name: 'Duplicate' }));
        await waitFor(() => expect(puts).toHaveLength(before + 1));
        expect(puts.at(-1)?.id).not.toBe('draft-gone');
        expect(puts.at(-1)?.body).toEqual(body);
    });

    it('reloads the server setup on draft_changed, says what changed, and starts nothing', async () => {
        const body = getMockedDraftBody({
            models: [{ model_id: 'model-a', backend: 'openvino', variant: 'original', device: null }],
            scenes: { source: 'set', scene_set_id: 'set-1' },
            environment_id: 'env-sim',
        });
        saved['draft-x'] = getMockedDraft({ id: 'draft-x', body });
        server.use(
            http.post('/api/projects/{project_id}/evaluation-drafts/{draft_id}/start', () => {
                // Another tab saved a different robot and two trials per scene meanwhile.
                saved['draft-x'] = getMockedDraft({
                    id: 'draft-x',
                    body: { ...body, environment_id: 'env-real', trials_per_scene: 2 },
                });
                return apiError(409, 'draft_changed', 'Changed', { body_hash: saved['draft-x'].body_hash });
            })
        );
        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-x' }));
        const start = await screen.findByRole('button', { name: 'Start evaluation' });
        await waitFor(() => expect(start).toBeEnabled());
        await userEvent.click(start);

        expect(await screen.findByText('Changed elsewhere · robot, run settings')).toBeInTheDocument();
        expect(screen.getByTestId('location').textContent).toContain('evaluations/new');
        // The picker shows the server's robot now.
        expect(
            await screen.findByRole('option', { name: 'reBot desk (real)', selected: true, hidden: true })
        ).toBeInTheDocument();
        await settle();
        // The server's setup is on screen as saved: nothing is saved back over it.
        expect(puts).toHaveLength(0);
    });

    it('turns read only with Duplicate when a save loses the race with Start (draft_submitted)', async () => {
        saved['draft-raced'] = getMockedDraft({ id: 'draft-raced', body: getMockedDraftBody() });
        server.use(
            http.put('/api/projects/{project_id}/evaluation-drafts/{draft_id}', () =>
                apiError(409, 'draft_submitted', 'Started meanwhile')
            )
        );
        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-raced' }));
        await pick(/Robot/, 'reBot desk twin (sim)');

        expect(await screen.findByText('Already used', {}, { timeout: AUTOSAVE_MS + 2000 })).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Duplicate' })).toBeInTheDocument();
    });

    it('lets Run again use the scenes as run then or as the set is now', async () => {
        const snapshot = getMockedEvaluation({
            id: 'evaluation-old',
            scene_set_id: 'set-1',
            scene_set_origin_id: 'set-1',
            scenes: [1, 2, 3].map((n) => getMockedScene({ id: `old${n}`, name: `Old ${n}` })),
        });
        server.use(
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => HttpResponse.json(snapshot)),
            http.get('/api/projects/{project_id}/scene-sets', () =>
                HttpResponse.json([{ ...SETS[0], scenes: SETS[0].scenes.slice(0, 2) }])
            )
        );
        saved['draft-again'] = getMockedDraft({
            id: 'draft-again',
            body: getMockedDraftBody({
                clone_of: 'evaluation-old',
                scenes: { source: 'snapshot', evaluation_id: 'evaluation-old' },
            }),
        });
        render(
            <Routes>
                <Route path='evaluations/new' element={<SetupPage />} />
            </Routes>,
            { route: newEvaluationUrl(PROJECT, { draftId: 'draft-again' }), path: '/projects/:project_id/*' }
        );
        // Opened without Run again's navigation state, the change comes from the two scene lists.
        const asRun = await screen.findByRole('button', { name: 'As run then · 3' });
        const now = screen.getByRole('button', { name: 'As it is now · 2' });
        expect(asRun).toHaveAttribute('aria-pressed', 'true');
        await userEvent.click(now);
        await settle();
        expect(lastPut()?.body.scenes).toEqual({ source: 'set', scene_set_id: 'set-1' });
    });

    it('lists three scenes in the schedule and the rest behind "N more"', async () => {
        saved['draft-ten'] = getMockedDraft({
            id: 'draft-ten',
            body: getMockedDraftBody({
                models: [
                    { model_id: 'model-a', backend: 'openvino', variant: 'original', device: null },
                    { model_id: 'model-b', backend: 'openvino', variant: 'original', device: null },
                ],
                scenes: { source: 'set', scene_set_id: 'set-10' },
            }),
        });
        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-ten' }));

        await waitFor(() => expect(screen.getAllByTestId('schedule-row')).toHaveLength(3));
        expect(screen.getByRole('button', { name: '7 more' })).toBeInTheDocument();
        expect(within(screen.getByLabelText('Total')).getByText('20')).toBeInTheDocument();
    });

    it('never starts an older draft: a failed save stays unsaved, shows beside Start, and Start saves it first', async () => {
        let failing = true;
        server.use(
            http.put('/api/projects/{project_id}/evaluation-drafts/{draft_id}', async ({ params, request }) => {
                const body = (await request.json()) as SchemaEvaluationDraftBody;
                puts.push({ id: String(params.draft_id), body });
                if (failing) {
                    return apiError(500, 'db', 'Database is locked');
                }
                saved[params.draft_id] = draftFromPut(String(params.draft_id), body);
                return HttpResponse.json(saved[params.draft_id]);
            })
        );
        saved['draft-robot'] = getMockedDraft({
            id: 'draft-robot',
            body: getMockedDraftBody({
                models: [{ model_id: 'model-a', backend: 'openvino', variant: 'original', device: null }],
                scenes: { source: 'set', scene_set_id: 'set-1' },
                environment_id: 'env-real',
            }),
        });
        renderSetup(newEvaluationUrl(PROJECT, { draftId: 'draft-robot' }));
        await pick(/Robot/, 'reBot desk twin (sim)');
        await waitFor(() => expect(puts).toHaveLength(1));
        expect(await screen.findByRole('alert')).toHaveTextContent('Not saved · Database is locked');

        // Start saves the edit again first; while the server refuses it, nothing starts.
        await userEvent.click(screen.getByRole('button', { name: 'Start evaluation' }));
        await waitFor(() => expect(puts).toHaveLength(2));
        expect(starts).toEqual([]);
        expect(screen.getByTestId('location').textContent).toContain('evaluations/new');

        failing = false;
        await userEvent.click(screen.getByRole('button', { name: 'Start evaluation' }));
        await waitFor(() => expect(starts).toEqual(['draft-robot']));
        expect(puts.at(-1)?.body.environment_id).toBe('env-sim');
        expect(saved['draft-robot'].body.environment_id).toBe('env-sim');
    });

    it('lets the operator pick RTC execution and sets horizon and guidance weight on the draft', async () => {
        renderSetup(newEvaluationUrl(PROJECT, { modelIds: ['model-a'] }));
        await screen.findByTestId('model-row-model-a');

        await pick(/Default execution/, /Real-time chunking/);
        expect(screen.getByRole('status', { name: 'RTC horizon' })).toHaveTextContent('25');
        expect(screen.getByRole('status', { name: 'Guidance weight' })).toHaveTextContent('5');
        await waitFor(() =>
            expect(lastPut()?.body.control?.execution).toMatchObject({
                mode: 'rtc',
                execution_horizon: 25,
                max_guidance_weight: 5,
            })
        );
    });

    it('lets one model override execution (e.g. Sync while default is RTC) while others inherit default', async () => {
        renderSetup(newEvaluationUrl(PROJECT, { modelIds: ['model-a', 'model-b'] }));
        await screen.findByTestId('model-row-model-a');

        await pick(/Default execution/, /Real-time chunking/);
        await pick(/Execution of pi05 r15\+r25/, /^Sync$/);
        await settle();

        expect(lastPut()?.body.control?.execution?.mode).toBe('rtc');
        expect(lastPut()?.body.models?.[0]?.execution).toBeNull();
        expect(lastPut()?.body.models?.[1]?.execution?.mode).toBe('sync');

        // Reverting back to Default clears the override
        await pick(/Execution of pi05 r15\+r25/, /^Default \(RTC\)$/);
        await settle();
        expect(lastPut()?.body.models?.[1]?.execution).toBeNull();
    });

    it('shows Request threshold for Synchronous execution, supports picking a custom model color, and lets adding the same model with another execution', async () => {
        renderSetup(newEvaluationUrl(PROJECT, { modelIds: ['model-a'] }));
        await screen.findByTestId('model-row-model-a');

        // Default is Sync -> Request threshold stepper is visible and starts at 0.50
        expect(screen.getByRole('status', { name: 'Request threshold' })).toHaveTextContent('0.50');
        await userEvent.click(screen.getByRole('button', { name: 'Less request threshold' }));
        await settle();
        expect(lastPut()?.body.control?.execution).toMatchObject({ mode: 'sync', request_threshold: 0.45 });

        // Pick a custom color for model-a
        await userEvent.click(screen.getByRole('button', { name: /Color of pi05 SPS \(s26c\)/ }));
        await userEvent.click(await screen.findByRole('button', { name: 'teal' }));
        await settle();
        expect(lastPut()?.body.models?.[0]?.color).toBe('teal');

        // Add the same model a second time -> automatically gets a distinct execution (RTC)
        await pick(/Add model/, /pi05 SPS \(s26c\).*compare execution/);
        await settle();
        expect(lastPut()?.body.models).toHaveLength(2);
        expect(lastPut()?.body.models?.[0]?.model_id).toBe('model-a');
        expect(lastPut()?.body.models?.[1]?.model_id).toBe('model-a');
        expect(lastPut()?.body.models?.[1]?.execution?.mode).toBe('rtc');
    });

    it('edits an existing evaluation in place via ?edit=<id> and saves via PUT /setup', async () => {
        const existing = getMockedEvaluation({
            id: 'eval-existing',
            environment_id: 'env-real',
            models: [
                {
                    model_id: 'model-a',
                    backend: 'openvino',
                    variant: 'original',
                    device: 'auto',
                    name: 'pi05 s26c (8k)',
                    color: 'blue',
                    execution: null,
                },
            ],
            trials: [
                {
                    index: 0,
                    model_id: 'model-a',
                    model_slot: 0,
                    scene_id: 's1',
                    repeat: 0,
                    prompt: 'Pick up the vial',
                    status: 'scored',
                    result: 'success',
                    label_ids: [],
                    notes: '',
                    aborts: 0,
                    attempt: 1,
                    revision: 1,
                    editable: true,
                },
                {
                    index: 1,
                    model_id: 'model-a',
                    model_slot: 0,
                    scene_id: 's2',
                    repeat: 0,
                    prompt: 'Pick up the vial',
                    status: 'pending',
                    result: null,
                    label_ids: [],
                    notes: '',
                    aborts: 0,
                    attempt: 0,
                    revision: 0,
                    editable: false,
                },
            ],
            n_scored: 1,
            n_trials: 2,
        });
        let putBody: SchemaEvaluationDraftBody | null = null;
        server.use(
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => HttpResponse.json(existing)),
            http.put('/api/projects/{project_id}/evaluations/{evaluation_id}/setup', async ({ request }) => {
                putBody = (await request.json()) as SchemaEvaluationDraftBody;
                return HttpResponse.json(existing);
            })
        );

        renderSetup(newEvaluationUrl(PROJECT, { editId: 'eval-existing' }));
        expect(await screen.findByRole('heading', { name: 'Edit evaluation' })).toBeInTheDocument();
        expect(screen.getByText('1 scored trial will be kept')).toBeInTheDocument();

        await userEvent.click(screen.getByRole('button', { name: 'Save changes' }));
        await waitFor(() => expect(putBody).not.toBeNull());
        expect(screen.getByTestId('location').textContent).toContain('/evaluations/eval-existing/run');
    });
});
