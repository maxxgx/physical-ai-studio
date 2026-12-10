import { beforeEach, describe, expect, it } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { Route, Routes, useLocation } from 'react-router';

import { SchemaSceneSet, SchemaSceneSetWrite } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { createFakeSession } from '../../../test-utils/fake-runtime-session';
import { getMockedDraft, getMockedDraftBody } from '../../../test-utils/mocks/mock-draft';
import { getMockedScene, getMockedSceneSet } from '../../../test-utils/mocks/mock-evaluation';
import { getMockedSessionEnvironment, getMockedSessionState } from '../../../test-utils/mocks/mock-observation';
import { render } from '../../../test-utils/render';
import { SetupPage } from '../setup/setup-page';
import { newEvaluationUrl } from '../urls';
import { WorkspaceRobotProvider } from '../workspace/evaluate-workspace';
import { sameAs, SceneDraft } from './scene-set-model';
import { SceneSetPage } from './scene-set-page';

const PROJECT = 'project-1';
const CAMERA = { camera_id: 'cam-1', key: 'overview', name: 'overview', width: 640, height: 480 };
const RETURN = newEvaluationUrl(PROJECT, { draftId: 'draft-1' });

let sets: Record<string, SchemaSceneSet> = {};
let writes: { method: string; body: SchemaSceneSetWrite }[] = [];
let captures: { photo?: boolean; camera_key?: string }[] = [];

/** The server's copy of a written set: an unnamed scene gets "Scene N". */
const stored = (id: string, body: SchemaSceneSetWrite): SchemaSceneSet =>
    getMockedSceneSet({
        id,
        name: body.name,
        scenes: (body.scenes ?? []).map((scene, index) => ({ ...scene, name: scene.name || `Scene ${index + 1}` })),
    });

const Location = () => {
    const location = useLocation();
    return <span data-testid='location'>{`${location.pathname}${location.search}`}</span>;
};

const renderEditor = (scene_set_id: string, cameras = [CAMERA], extraQuery = '') => {
    const session = createFakeSession(getMockedSessionState({ environment: getMockedSessionEnvironment({ cameras }) }));
    render(
        <WorkspaceRobotProvider>
            <session.Provider>
                <Routes>
                    <Route path='evaluations/scene-sets/:scene_set_id' element={<SceneSetPage />} />
                    <Route path='evaluations/new' element={<SetupPage />} />
                </Routes>
                <Location />
            </session.Provider>
        </WorkspaceRobotProvider>,
        {
            route: `/projects/${PROJECT}/evaluations/scene-sets/${scene_set_id}?return=${encodeURIComponent(RETURN)}${extraQuery}`,
            path: '/projects/:project_id/*',
        }
    );
    return session;
};

beforeEach(() => {
    writes = [];
    captures = [];
    sets = {
        'set-1': getMockedSceneSet({
            id: 'set-1',
            name: 'Desk twin',
            scenes: [
                getMockedScene({
                    id: 'a',
                    name: 'Bracket',
                    prompt: 'Put the bracket away',
                    photo: 'p-old',
                    start: null,
                }),
            ],
        }),
    };
    server.use(
        http.get('/api/projects/{project_id}/scene-sets', () => HttpResponse.json(Object.values(sets))),
        http.get('/api/projects/{project_id}/scene-sets/{scene_set_id}', ({ params }) =>
            HttpResponse.json(sets[String(params.scene_set_id)])
        ),
        http.post('/api/projects/{project_id}/scene-sets', async ({ request }) => {
            const body = (await request.json()) as SchemaSceneSetWrite;
            writes.push({ method: 'POST', body });
            sets['set-new'] = stored('set-new', body);
            return HttpResponse.json(sets['set-new'], { status: 201 });
        }),
        http.put('/api/projects/{project_id}/scene-sets/{scene_set_id}', async ({ params, request }) => {
            const body = (await request.json()) as SchemaSceneSetWrite;
            writes.push({ method: 'PUT', body });
            sets[String(params.scene_set_id)] = stored(String(params.scene_set_id), body);
            return HttpResponse.json(sets[String(params.scene_set_id)]);
        }),
        http.post('/api/projects/{project_id}/scene-photos/capture', async ({ request }) => {
            const body = (await request.json()) as { photo?: boolean; camera_key?: string };
            captures.push(body);
            return HttpResponse.json({
                photo: body.photo === false ? null : `p-new-${captures.length}`,
                start: { joints: { shoulder_pan: captures.length } },
                camera_key: body.photo === false ? null : body.camera_key,
                camera_photos:
                    body.photo === false
                        ? {}
                        : {
                              [body.camera_key ?? '']: `p-new-${captures.length}`,
                              useful_right: `p-wrist-${captures.length}`,
                          },
            });
        }),
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json([])),
        http.get('/api/projects/{project_id}/environments', () => HttpResponse.json([])),
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json([])),
        http.get('/api/projects/{project_id}/evaluation-drafts/{draft_id}', () =>
            HttpResponse.json(getMockedDraft({ body: getMockedDraftBody() }))
        ),
        http.put('/api/projects/{project_id}/evaluation-drafts/{draft_id}', async ({ request }) =>
            HttpResponse.json(getMockedDraft({ body: getMockedDraftBody(await request.json()) }))
        )
    );
});

describe('SceneSetPage', () => {
    it('opens a new set on its first prompt, saves a prompt-only scene, and setup shows the name the server gave it', async () => {
        renderEditor('new');

        const prompt = await screen.findByRole('textbox', { name: /Model prompt/ });
        await waitFor(() => expect(prompt).toHaveFocus());
        await userEvent.type(prompt, 'Close the top drawer');
        await userEvent.click(screen.getByRole('button', { name: 'Save' }));

        await waitFor(() => expect(writes).toHaveLength(1));
        expect(writes[0].body.scenes?.[0]).toMatchObject({ name: '', prompt: 'Close the top drawer' });
        const scenes = await screen.findByRole('region', { name: 'Scenes' });
        expect(await within(scenes).findByText('Scene 1')).toBeInTheDocument();
    });

    it('retakes a photo as a new photo, which setup then shows', async () => {
        renderEditor('set-1');

        await userEvent.click(await screen.findByRole('button', { name: 'Retake' }));
        await waitFor(() =>
            expect(captures).toEqual([{ session_id: 'session-1', camera_key: 'overview', photo: true }])
        );
        await userEvent.click(screen.getByRole('button', { name: 'Save' }));

        await waitFor(() => expect(writes[0]?.body.scenes?.[0].photo).toBe('p-new-1'));
        const scenes = await screen.findByRole('region', { name: 'Scenes' });
        await waitFor(() => expect(scenes.querySelector('img')?.getAttribute('src')).toContain('p-new-1'));
    });

    it('retakes from the camera the photo was taken with, and saves which camera took the new one', async () => {
        const WRIST = { camera_id: 'cam-0', key: 'useful_right', name: 'useful_right', width: 640, height: 480 };
        const OVERHEAD = { camera_id: 'cam-2', key: 'overhead', name: 'overhead', width: 640, height: 480 };
        sets['set-1'] = { ...sets['set-1'], scenes: [{ ...sets['set-1'].scenes[0], photo_camera: 'overhead' }] };
        renderEditor('set-1', [WRIST, OVERHEAD]);

        await userEvent.click(await screen.findByRole('button', { name: 'Retake' }));
        await waitFor(() =>
            expect(captures).toEqual([{ session_id: 'session-1', camera_key: 'overhead', photo: true }])
        );
        await userEvent.click(screen.getByRole('button', { name: 'Save' }));
        await waitFor(() =>
            expect(writes[0]?.body.scenes?.[0]).toMatchObject({
                photo: 'p-new-1',
                photo_camera: 'overhead',
                camera_photos: { overhead: 'p-new-1', useful_right: 'p-wrist-1' },
            })
        );
    });

    it('shows the edges of the scene photo over the live camera from the start, with an Align button to change mode or hide it', async () => {
        renderEditor('set-1');

        await userEvent.click(await screen.findByRole('button', { name: 'Live' }));
        const photo = screen.getByRole('region', { name: 'Photo' });
        expect(await within(photo).findByTestId('camera-alignment-overlay')).toBeInTheDocument();
        await userEvent.click(within(photo).getByRole('button', { name: 'Align overview' }));
        const dialog = await screen.findByRole('dialog');
        expect(within(dialog).getByRole('button', { name: 'Edges' })).toHaveAttribute('aria-pressed', 'true');
        await userEvent.click(within(dialog).getByRole('switch', { name: 'Show overlay' }));
        expect(within(photo).queryByTestId('camera-alignment-overlay')).not.toBeInTheDocument();
    });

    it('replaces the start pose without a photo', async () => {
        renderEditor('set-1');

        await userEvent.click(await screen.findByRole('button', { name: 'Save current pose' }));
        await waitFor(() =>
            expect(captures).toEqual([{ session_id: 'session-1', camera_key: 'overview', photo: false }])
        );
        expect(await screen.findByText('Start pose saved')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: 'Save' }));

        await waitFor(() => expect(writes[0]?.body.scenes?.[0]).toMatchObject({ photo: 'p-old' }));
        expect(writes[0].body.scenes?.[0].start).toEqual({ joints: { shoulder_pan: 1 } });
    });

    it('prefills a new scene prompt from the model/dataset default prompt and carries it to added scenes', async () => {
        renderEditor('new', [CAMERA], `&prompt=${encodeURIComponent('Pick up the vials')}`);

        const prompt = await screen.findByLabelText(/Model prompt/);
        expect(prompt).toHaveValue('Pick up the vials');

        await userEvent.click(screen.getByRole('button', { name: 'Add scene' }));
        expect(screen.getByLabelText(/Model prompt/)).toHaveValue('Pick up the vials');
    });

    it('lays out a robot without a camera as a list and a form with a small photo slot', async () => {
        renderEditor('set-1', []);

        expect(await screen.findByRole('complementary', { name: 'Scene' })).toBeInTheDocument();
        expect(screen.queryByRole('region', { name: 'Photo' })).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Live' })).not.toBeInTheDocument();
        expect(within(screen.getByRole('complementary', { name: 'Scene' })).getByText('Photo')).toBeInTheDocument();
    });
});

describe('sameAs', () => {
    const scene = (overrides: Partial<SceneDraft>): SceneDraft => ({
        id: 'x',
        name: '',
        prompt: 'Close the drawer',
        objects: [],
        photo: null,
        start: null,
        photo_camera: null,
        camera_photos: null,
        ...overrides,
    });

    it('flags a scene only when its prompt, photo and pose all match an earlier one', () => {
        const pose = { joints: { shoulder_pan: 3 } };
        expect(sameAs([scene({}), scene({})], 1)).toBe(0);
        expect(sameAs([scene({ photo: 'p1', start: pose }), scene({ photo: 'p1', start: pose })], 1)).toBe(0);
        expect(sameAs([scene({ photo: 'p1' }), scene({ photo: 'p2' })], 1)).toBe(-1);
        expect(sameAs([scene({ start: pose }), scene({})], 1)).toBe(-1);
        expect(sameAs([scene({}), scene({ prompt: 'Open the drawer' })], 1)).toBe(-1);
    });

    it('shows the flag in the list', async () => {
        sets['set-1'] = getMockedSceneSet({
            id: 'set-1',
            scenes: [
                getMockedScene({ id: 'a', name: '', prompt: 'Close', photo: 'p1' }),
                getMockedScene({ id: 'b', name: '', prompt: 'Close', photo: 'p1' }),
                getMockedScene({ id: 'c', name: '', prompt: 'Close', photo: 'p2' }),
            ],
        });
        renderEditor('set-1');

        const list = await screen.findByRole('complementary', { name: 'Scenes' });
        expect(await within(list).findAllByText('Same as scene 1')).toHaveLength(1);
    });
});
