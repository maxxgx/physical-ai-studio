// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaLabelSuggestion, SchemaSceneSet, SchemaSessionState } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedSceneSet } from '../../../test-utils/mocks/mock-evaluation';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { render } from '../../../test-utils/render';
import { getEffectiveBindings } from '../../hotkeys/key-combo';
import { Statuses } from '../../runtime-session/runtime-session-provider';
import { EvaluationProvider } from '../evaluation-context';
import { labelKeyProblem } from '../labels';
import { EvaluationSetup, whyNotPreparable } from './evaluation-setup';
import { whyLabelsInvalid } from './label-setup';
import { SceneSetDraft, whyNotSavable } from './scene-set-editor';

const PROJECT_ID = 'project-1';

const STATE: SchemaSessionState = {
    session_id: 'session-1',
    environment: {
        environment_id: 'environment-1',
        name: 'reBot desk',
        robot_id: 'robot-1',
        leader_id: null,
        autopilot: false,
        joint_names: [],
        cameras: [{ camera_id: 'camera-1', name: 'Overview', key: 'overview', width: 640, height: 480 }],
    },
    control: null,
};

const session: { state: SchemaSessionState | null; statuses: Statuses } = { state: STATE, statuses: {} };

rs.mock('../../runtime-session/runtime-session-provider', () => ({
    failureOf: (statuses: Statuses, component: string) =>
        statuses[component]?.state === 'failed' ? (statuses[component].error ?? 'Failed') : null,
    useRuntimeSession: () => ({ state: session.state, statuses: session.statuses, send: rs.fn() }),
}));

rs.mock('../../runtime-session/workspace/inference-settings', () => ({
    useInferenceSettings: () => ({ mode: 'sync', hz: 30, threshold: 0.5 }),
}));

const MODELS = [
    getMockedModel({ id: 'model-a', name: 'F2', version: 2, available_backends: ['openvino', 'torch'] }),
    getMockedModel({ id: 'model-b', name: 'H2', available_backends: ['openvino'] }),
    getMockedModel({ id: 'model-c', name: 'No export', available_backends: [] }),
];

const created: { evaluation: unknown; dataset: unknown } = { evaluation: null, dataset: null };

const useBackend = (
    sceneSets: SchemaSceneSet[],
    {
        suggestions = [],
        bindings = {},
    }: { suggestions?: SchemaLabelSuggestion[]; bindings?: Record<string, string> } = {}
) =>
    server.use(
        http.get('/api/settings', () => HttpResponse.json({ hotkeys: { bindings } } as never)),
        http.get('/api/projects/{project_id}/evaluations/label-suggestions', () => HttpResponse.json(suggestions)),
        http.get('/api/projects/{project_id}/scene-sets', () => HttpResponse.json(sceneSets)),
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json([])),
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json(MODELS)),
        http.get('/api/system/devices/inference', () => HttpResponse.json([])),
        http.post('/api/dataset', async ({ request }) => {
            created.dataset = await request.json();
            return HttpResponse.json({ ...(created.dataset as object), id: 'dataset-eval' } as never, { status: 201 });
        }),
        http.post('/api/projects/{project_id}/evaluations', async ({ request }) => {
            created.evaluation = await request.json();
            return HttpResponse.json({ id: 'evaluation-1' } as never, { status: 201 });
        })
    );

const renderSetup = (query = '') =>
    render(
        <EvaluationProvider isActive>
            <EvaluationSetup />
        </EvaluationProvider>,
        { route: `/projects/${PROJECT_ID}/evaluate${query}`, path: '/projects/:project_id/evaluate' }
    );

beforeEach(() => {
    session.state = STATE;
    session.statuses = {};
    created.evaluation = null;
    created.dataset = null;
});

describe('EvaluationSetup', () => {
    it('offers to create a scene set on the first visit', async () => {
        useBackend([]);
        renderSetup();

        expect(await screen.findByText('No scene sets yet')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: 'Create scene set' }));
        expect(await screen.findByLabelText(/scene set name/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Save scene set' })).toBeDisabled();
        expect(screen.getByText('Name the scene set.')).toBeInTheDocument();
    });

    it('keeps Prepare off until a model is chosen, then creates the dataset and the evaluation', async () => {
        useBackend([getMockedSceneSet()]);
        renderSetup('?model_id=model-a');

        // The model from the Models page is selected; preparing needs nothing more.
        expect(await screen.findByText('F2 v2')).toBeInTheDocument();
        expect(screen.getByText(/1 model × 1 scene × 1 repeat =/)).toBeInTheDocument();
        const prepare = screen.getByRole('button', { name: 'Prepare evaluation' });
        await waitFor(() => expect(prepare).toBeEnabled());

        await userEvent.click(prepare);
        await waitFor(() => expect(created.evaluation).not.toBeNull());
        expect(created.dataset).toEqual(
            expect.objectContaining({
                environment_id: 'environment-1',
                default_task: 'Put the battery in the blue box',
            })
        );
        expect(created.evaluation).toEqual(
            expect.objectContaining({
                scene_set_id: 'set-1',
                dataset_id: 'dataset-eval',
                environment_id: 'environment-1',
                trials_per_scene: 1,
                order: 'blocked',
                time_limit_s: 60,
                models: [expect.objectContaining({ model_id: 'model-a', backend: 'openvino', device: 'auto' })],
                labels: [],
            })
        );
    });

    it('reuses the labels of earlier evaluations, adds typed ones and the preset, and sends them with the evaluation', async () => {
        useBackend([getMockedSceneSet()], {
            suggestions: [
                { name: 'Slip', color: 'purple', key: 'd', evaluations: 2 },
                { name: 'Regrasp', color: 'teal', key: null, evaluations: 1 },
                { name: 'Timeout', color: 'gray', key: null, evaluations: 3 },
            ],
        });
        renderSetup('?model_id=model-a');

        const earlier = await screen.findByRole('group', { name: 'Labels from earlier evaluations' });
        // Timeout is not offered: every evaluation has it.
        expect(within(earlier).queryByRole('button', { name: /timeout/i })).not.toBeInTheDocument();
        await userEvent.click(within(earlier).getByRole('button', { name: 'Reuse all 2' }));
        expect(screen.queryByRole('group', { name: 'Labels from earlier evaluations' })).not.toBeInTheDocument();

        await userEvent.type(screen.getByRole('textbox', { name: 'New label' }), 'Collision{Enter}');
        await userEvent.type(screen.getByRole('textbox', { name: 'New label' }), 'slip{Enter}');
        expect(screen.getByText('This evaluation has slip already.')).toBeInTheDocument();
        await userEvent.clear(screen.getByRole('textbox', { name: 'New label' }));
        await userEvent.click(screen.getByRole('button', { name: 'Add the Pick and place preset' }));

        const list = screen.getByRole('list', { name: 'Labels for this evaluation' });
        expect(
            within(list)
                .getAllByRole('textbox', { name: 'Label name' })
                .map((field) => (field as HTMLInputElement).value)
        ).toEqual(['Slip', 'Regrasp', 'Collision', 'Wrong box', 'Dropped', 'Human touch', 'Wrong object']);
        expect(within(list).getByText(/Always there/)).toBeInTheDocument();

        await userEvent.click(screen.getByRole('button', { name: 'Prepare evaluation' }));
        await waitFor(() => expect(created.evaluation).not.toBeNull());
        const labels = (created.evaluation as { labels: { name: string; color: string; key: string | null }[] }).labels;
        expect(labels.slice(0, 3)).toEqual([
            { name: 'Slip', color: 'purple', key: 'd' },
            { name: 'Regrasp', color: 'teal', key: null },
            { name: 'Collision', color: 'blue', key: null },
        ]);
        expect(labels).toHaveLength(7);
    });

    it('gives the Pick and place preset its keys, and the colour and key a name had in earlier evaluations', async () => {
        useBackend([getMockedSceneSet()], {
            // Dropped was purple, with no key; Wrong box had B. Slip has O, which Wrong object would take.
            suggestions: [
                { name: 'Dropped', color: 'purple', key: null, evaluations: 1 },
                { name: 'wrong box', color: 'red', key: 'b', evaluations: 2 },
                { name: 'Slip', color: 'teal', key: 'o', evaluations: 1 },
            ],
            bindings: { 'evaluation.start_trial': 'H' }, // Studio has H: Human touch goes without a key
        });
        renderSetup('?model_id=model-a');

        const earlier = await screen.findByRole('group', { name: 'Labels from earlier evaluations' });
        await userEvent.click(within(earlier).getByRole('button', { name: /^Slip/ }));
        await userEvent.click(screen.getByRole('button', { name: 'Add the Pick and place preset' }));

        const list = screen.getByRole('list', { name: 'Labels for this evaluation' });
        const names = within(list)
            .getAllByRole('textbox', { name: 'Label name' })
            .map((field) => (field as HTMLInputElement).value);
        expect(names).toEqual(['Slip', 'wrong box', 'Dropped', 'Human touch', 'Wrong object']);
        const keyOf = (name: string) =>
            (within(list).getByRole('textbox', { name: `Key for ${name}` }) as HTMLInputElement).value;
        expect(names.map(keyOf)).toEqual(['O', 'B', 'X', '', '']);
        expect(screen.getByRole('button', { name: 'Add the Pick and place preset' })).toBeDisabled();

        await userEvent.click(screen.getByRole('button', { name: 'Prepare evaluation' }));
        await waitFor(() => expect(created.evaluation).not.toBeNull());
        const labels = (created.evaluation as { labels: { name: string; color: string; key: string | null }[] }).labels;
        expect(labels).toEqual([
            { name: 'Slip', color: 'teal', key: 'o' },
            { name: 'wrong box', color: 'red', key: 'b' },
            { name: 'Dropped', color: 'purple', key: 'x' },
            { name: 'Human touch', color: 'blue', key: null },
            { name: 'Wrong object', color: 'orange', key: null },
        ]);
    });

    it('adds the Pick and place preset with W, X, H and O in a project without earlier evaluations', async () => {
        useBackend([getMockedSceneSet()]);
        renderSetup('?model_id=model-a');

        await userEvent.click(await screen.findByRole('button', { name: 'Add the Pick and place preset' }));
        await userEvent.click(screen.getByRole('button', { name: 'Prepare evaluation' }));
        await waitFor(() => expect(created.evaluation).not.toBeNull());
        expect((created.evaluation as { labels: unknown[] }).labels).toEqual([
            { name: 'Wrong box', color: 'blue', key: 'w' },
            { name: 'Dropped', color: 'orange', key: 'x' },
            { name: 'Human touch', color: 'purple', key: 'h' },
            { name: 'Wrong object', color: 'teal', key: 'o' },
        ]);
    });

    it('stops at 32 labels with Timeout, says which did not fit, and never sends more', async () => {
        useBackend([getMockedSceneSet()], {
            suggestions: Array.from({ length: 33 }, (_, i) => ({
                name: `L${i + 1}`,
                color: 'blue' as const,
                key: null,
                evaluations: 1,
            })),
        });
        renderSetup('?model_id=model-a');

        await userEvent.click(await screen.findByRole('button', { name: 'Reuse all 33' }));
        expect(screen.getByText(/at most 32 labels, Timeout included\. Not added: L32, L33\./)).toBeInTheDocument();
        expect(screen.getAllByRole('textbox', { name: 'Label name' })).toHaveLength(31);

        await userEvent.click(screen.getByRole('button', { name: 'Prepare evaluation' }));
        await waitFor(() => expect(created.evaluation).not.toBeNull());
        expect((created.evaluation as { labels: unknown[] }).labels).toHaveLength(31);
    });

    it('refuses a label key that scores the trial or is a Studio hotkey', async () => {
        useBackend([getMockedSceneSet()], { bindings: { 'evaluation.start_trial': 'G' } });
        renderSetup('?model_id=model-a');

        await userEvent.type(await screen.findByRole('textbox', { name: 'New label' }), 'Slip{Enter}');
        const key = screen.getByRole('textbox', { name: 'Key for Slip' });
        await userEvent.type(key, 's');
        expect(await screen.findByText('S scores the trial.')).toBeInTheDocument();
        expect(screen.getByText('Fix the label keys.')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Prepare evaluation' })).toBeDisabled();

        await userEvent.clear(key);
        await userEvent.type(key, 'g');
        expect(await screen.findByText("G is Studio's key for Start trial.")).toBeInTheDocument();

        await userEvent.clear(key);
        await userEvent.type(key, 'd');
        await waitFor(() => expect(screen.getByRole('button', { name: 'Prepare evaluation' })).toBeEnabled());
    });

    it('says why Prepare is off without a model', async () => {
        useBackend([getMockedSceneSet()]);
        renderSetup();

        expect(await screen.findByText('Add the models to compare.')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Prepare evaluation' })).toBeDisabled();
    });
});

describe('label keys', () => {
    const bindings = getEffectiveBindings({});

    it('takes one letter or digit, never S, F or a key Studio or another label has', () => {
        expect(labelKeyProblem('d', { otherKeys: [], bindings })).toBeNull();
        expect(labelKeyProblem('', { otherKeys: [], bindings })).toBeNull();
        expect(labelKeyProblem('7', { otherKeys: [], bindings })).toBeNull();
        expect(labelKeyProblem('f', { otherKeys: [], bindings })).toBe('F scores the trial.');
        expect(labelKeyProblem(' ', { otherKeys: [], bindings })).toBe('One letter or digit.');
        expect(labelKeyProblem('d', { otherKeys: ['D'], bindings })).toBe('Another label has D.');
        expect(labelKeyProblem('r', { otherKeys: [], bindings: { ...bindings, 'recording.start_episode': 'R' } })).toBe(
            "R is Studio's key for Start episode."
        );
    });

    it('needs a name for every label, once', () => {
        const label = (name: string, key = '') => ({ id: name, name, color: 'blue' as const, key });
        expect(whyLabelsInvalid([label('Slip'), label('Regrasp')], bindings)).toBeNull();
        expect(whyLabelsInvalid([label(' ')], bindings)).toBe('Every label needs a name.');
        expect(whyLabelsInvalid([label('Slip'), label('slip ')], bindings)).toBe('Two labels have the same name.');
        expect(whyLabelsInvalid([label('Slip', 's')], bindings)).toBe('Fix the label keys.');
        const many = Array.from({ length: 32 }, (_, i) => label(`L${i}`));
        // Checked before Prepare creates the dataset.
        expect(whyLabelsInvalid(many, bindings)).toBe('At most 31 labels besides Timeout.');
    });
});

describe('whyNotPreparable', () => {
    const ready = {
        state: STATE,
        environmentFailure: null,
        sceneSet: getMockedSceneSet(),
        models: [{ model_id: 'model-a', backend: 'openvino', device: 'auto' }],
        datasetName: 'Eval',
        timeLimit: 60,
        isEditing: false,
    };

    it('is ready with a scene set, a model, a dataset name and a time limit', () => {
        expect(whyNotPreparable(ready)).toBeNull();
    });

    it('needs a connected, saved environment', () => {
        expect(whyNotPreparable({ ...ready, state: null })).toMatch(/connecting/i);
        expect(whyNotPreparable({ ...ready, state: { ...STATE, environment: null } })).toMatch(/environment/i);
        expect(whyNotPreparable({ ...ready, environmentFailure: 'Port busy' })).toMatch(/Port busy/);
    });

    it('needs the scene set saved, with scenes', () => {
        expect(whyNotPreparable({ ...ready, isEditing: true })).toMatch(/save the scene set/i);
        expect(whyNotPreparable({ ...ready, sceneSet: undefined })).toMatch(/scene set/i);
        expect(whyNotPreparable({ ...ready, sceneSet: getMockedSceneSet({ scenes: [] }) })).toMatch(/no scenes/i);
    });

    it('takes one to four models', () => {
        expect(whyNotPreparable({ ...ready, models: [] })).toMatch(/models/i);
        const five = Array.from({ length: 5 }, (_, index) => ({
            model_id: `m${index}`,
            backend: 'openvino',
            device: 'auto',
        }));
        expect(whyNotPreparable({ ...ready, models: five })).toMatch(/at most 4/i);
    });

    it('needs a time limit and a dataset name', () => {
        expect(whyNotPreparable({ ...ready, timeLimit: Number.NaN })).toMatch(/time limit/i);
        expect(whyNotPreparable({ ...ready, datasetName: '  ' })).toMatch(/dataset/i);
    });
});

describe('SceneSetEditor', () => {
    it('keeps a photo in the draft until Save, then saves it with its start pose', async () => {
        useBackend([]);
        const requests: { path: string; body: unknown }[] = [];
        const START = { joints: { 'shoulder_pan.pos': 12.5 }, sim_seed: 900004, sim_objects: null };
        server.use(
            http.post('/api/projects/{project_id}/scene-photos/capture', async ({ request }) => {
                requests.push({ path: 'capture', body: await request.json() });
                return HttpResponse.json({ photo: `${'a'.repeat(32)}.jpg`, start: START }, { status: 201 });
            }),
            http.post('/api/projects/{project_id}/scene-sets', async ({ request }) => {
                const body = (await request.json()) as SchemaSceneSet;
                requests.push({ path: 'create', body });
                return HttpResponse.json({ ...body, id: 'set-1', project_id: PROJECT_ID }, { status: 201 });
            })
        );
        renderSetup();

        expect(await screen.findByText('No scene sets yet')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: 'Create scene set' }));
        await userEvent.type(await screen.findByLabelText(/scene set name/i), 'Desk');
        await userEvent.type(screen.getByLabelText(/spot label/i), 'S1 · CPU');
        await userEvent.type(screen.getByLabelText(/^prompt/i), 'Put the CPU in the red bucket');
        await userEvent.click(screen.getByRole('button', { name: 'Take photo' }));

        expect(await screen.findByText('Not saved yet')).toBeInTheDocument();
        expect(screen.getByText('1 new photo · kept when you save')).toBeInTheDocument();
        expect(screen.getByRole('heading', { name: 'New scene set' })).toBeInTheDocument();
        expect(requests.map(({ path }) => path)).toEqual(['capture']);
        expect(requests[0].body).toEqual({ session_id: 'session-1', camera_key: 'overview', photo: true });

        await userEvent.click(screen.getByRole('button', { name: 'Save scene set' }));
        await waitFor(() => expect(requests.map(({ path }) => path)).toEqual(['capture', 'create']));
        const saved = requests[1].body as SchemaSceneSet;
        expect(saved.scenes[0]).toEqual(
            expect.objectContaining({ photo: `${'a'.repeat(32)}.jpg`, start: START, name: 'S1 · CPU' })
        );
    });
});

describe('whyNotSavable', () => {
    const scene = { id: 'a', name: 'S1', prompt: 'Put it in', objects: '', photo: null, start: null };
    const draft = (overrides: Partial<SceneSetDraft>): SceneSetDraft => ({
        id: null,
        name: 'Set',
        scenes: [scene],
        ...overrides,
    });

    it('needs a name and a spot label and prompt for every scene', () => {
        expect(whyNotSavable(draft({}))).toBeNull();
        expect(whyNotSavable(draft({ name: '' }))).toMatch(/name/i);
        expect(whyNotSavable(draft({ scenes: [] }))).toMatch(/add a scene/i);
        expect(whyNotSavable(draft({ scenes: [scene, { ...scene, id: 'b', prompt: ' ' }] }))).toBe(
            'Scene 2 needs a spot label and a prompt.'
        );
    });
});
