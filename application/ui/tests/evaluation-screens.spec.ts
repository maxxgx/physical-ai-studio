import { HttpResponse } from 'msw';

import { getMockedDraft, getMockedDraftBody } from '../src/test-utils/mocks/mock-draft';
import { getMockedLiveTrial } from '../src/test-utils/mocks/mock-evaluation';
import { getMockedObservation } from '../src/test-utils/mocks/mock-observation';
import {
    baseHandlers,
    EVAL_MODELS,
    loadedModel,
    MODELS,
    PROJECT_ID,
    routeImages,
    routeSession,
    runEvaluation,
    SCENE_SET,
    SCENES,
    sessionState,
} from './evaluation-fixtures';
import { expect, http, test } from './fixtures';

/** Set to a folder to keep the screenshots, e.g. SCREENS_DIR=~/evidence/shots. */
const SCREENS_DIR = process.env.SCREENS_DIR;

const json = (body: unknown): never => HttpResponse.json(body as never) as never;

const shoot = async (page: import('@playwright/test').Page, name: string) => {
    // Let camera frames and images arrive.
    await page.waitForTimeout(600);
    if (SCREENS_DIR) {
        await page.screenshot({ path: `${SCREENS_DIR}/${name}.png` });
    }
};

test.beforeEach(async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await routeImages(page);
});

test('evaluate-setup: two models, one Device, Start in view', async ({ page, network }) => {
    const body = getMockedDraftBody({
        models: [
            { model_id: 'm-s26c', backend: 'openvino', variant: 'original', device: null },
            { model_id: 'm-r15', backend: 'openvino', variant: 'original', device: null },
        ],
        device: 'GPU',
        scenes: { source: 'set', scene_set_id: SCENE_SET.id },
        environment_id: 'env-sim',
        labels: [
            { name: 'Wrong box', key: 'w', color: null },
            { name: 'Dropped', key: 'x', color: null },
            { name: 'Human touch', key: 'h', color: null },
            { name: 'Wrong object', key: 'o', color: null },
            { name: 'Regrasp', key: 'g', color: null },
        ],
    });
    network.use(
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluations', () => json([runEvaluation(6)])),
        http.get('/api/projects/{project_id}/evaluation-drafts/{draft_id}', () =>
            json(getMockedDraft({ id: 'd1', body }))
        ),
        http.put('/api/projects/{project_id}/evaluation-drafts/{draft_id}', async ({ request }) =>
            json(getMockedDraft({ id: 'd1', body: (await request.json()) as never }))
        )
    );
    await page.goto(`/projects/${PROJECT_ID}/evaluations/new?draft=d1`);
    await expect(page.getByRole('button', { name: 'Start evaluation' })).toBeInViewport({ ratio: 1, timeout: 20_000 });
    await shoot(page, 'evaluate-setup');
});

const runHandlers = (evaluation: ReturnType<typeof runEvaluation>) => [
    ...baseHandlers(),
    http.get('/api/projects/{project_id}/evaluations', () => json([evaluation])),
    http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => json(evaluation)),
    http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/prepare', () =>
        json({ trial: evaluation.trials?.[0], model: loadedModel('m-s26c') })
    ),
];

test('evaluate-run: prepare trial 01, loading the exact model', async ({ page, network }) => {
    const evaluation = runEvaluation(0, { id: 'e-8dec', startedAt: '2026-12-08T09:14:00Z' });
    network.use(...runHandlers(evaluation));
    await routeSession(page, sessionState());
    await page.goto(`/projects/${PROJECT_ID}/evaluations/e-8dec/run`);
    await expect(page.getByRole('heading', { name: 'Prepare trial 01' })).toBeVisible({ timeout: 20_000 });
    await shoot(page, 'evaluate-run');
});

test('evaluate-run-running: the model drives trial 04', async ({ page, network }) => {
    const startedAt = new Date(Date.now() - 18_000).toISOString();
    const base = runEvaluation(3);
    const evaluation = {
        ...base,
        trials: base.trials?.map((trial) =>
            trial.index === 3 ? { ...trial, status: 'running' as const, attempt: 1, started_at: startedAt } : trial
        ),
        current_trial: 3,
        live: getMockedLiveTrial({ index: 3, phase: 'running', since: startedAt, control_acked_at: startedAt }),
    };
    network.use(...runHandlers(evaluation));
    await routeSession(
        page,
        sessionState({
            model: loadedModel('m-s26c'),
            control: { type: 'model', hz: 15 } as never,
            dataset: {
                dataset_id: 'd',
                name: 'd',
                fps: 15,
                fps_fixed: false,
                is_recording: true,
                episodes_recorded: 3,
            },
        })
    );
    await page.goto(`/projects/${PROJECT_ID}/evaluations/e-7dec/run`);
    await expect(page.getByRole('button', { name: /Stop trial/ })).toBeInViewport({ ratio: 1, timeout: 20_000 });
    await expect(page.getByRole('button', { name: /Success/ })).toBeInViewport({ ratio: 1 });
    await shoot(page, 'evaluate-run-running');
});

const realRunHandlers = () => {
    const evaluation = runEvaluation(4, { id: 'e-real', startedAt: '2026-12-08T09:14:00Z', environment: 'env-real' });
    return [
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluations', () => json([evaluation])),
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => json(evaluation)),
        http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/prepare', () =>
            json({ trial: evaluation.trials?.[4], model: loadedModel('m-s26c') })
        ),
    ];
};

const leaderOff = {
    shoulder_lift: 14,
    shoulder_pan: -8,
    elbow_flex: 5,
    wrist_flex: 3,
    wrist_yaw: 1,
    wrist_roll: 2,
    gripper: -30,
};

test('evaluate-run-reset-real: match the leader to the arm, six joints', async ({ page, network }) => {
    network.use(...realRunHandlers());
    await routeSession(page, sessionState({ model: loadedModel('m-s26c') }, true), {
        real: true,
        observation: getMockedObservation({ frames: [] }, leaderOff),
    });
    await page.goto(`/projects/${PROJECT_ID}/evaluations/e-real/run`);
    await expect(page.getByText('Match the leader to the arm')).toBeVisible({ timeout: 20_000 });
    await shoot(page, 'evaluate-run-reset-real');
});

test('evaluate-run-reset-pose: the leader in control, move to start pose', async ({ page, network }) => {
    network.use(...realRunHandlers());
    // The follower 6° off scene 3's saved pose at the shoulder.
    const state = Object.fromEntries(
        Object.entries(SCENES[2].start?.joints ?? {}).map(([name, value]) => [
            name,
            name === 'shoulder_lift' ? value - 6 : name === 'shoulder_pan' ? value + 2 : value,
        ])
    );
    await routeSession(
        page,
        sessionState({ model: loadedModel('m-s26c'), control: { type: 'teleop', hz: 30, grace_s: 3 } as never }, true),
        { real: true, observation: getMockedObservation({ frames: [], state }, {}) }
    );
    await page.goto(`/projects/${PROJECT_ID}/evaluations/e-real/run`);
    await expect(page.getByText('Move to start pose')).toBeVisible({ timeout: 20_000 });
    await page.getByRole('checkbox', { name: /matches photo/ }).click();
    await shoot(page, 'evaluate-run-reset-pose');
});

test('evaluate-results: 7 Dec, 21:00', async ({ page, network }) => {
    const finished = runEvaluation(6);
    const unfinished = runEvaluation(2, { id: 'e-2240', startedAt: '2026-12-07T22:40:00Z' });
    const older = runEvaluation(6, { id: 'e-5dec', startedAt: '2026-12-05T23:10:00Z' });
    network.use(
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluations', () =>
            json([finished, unfinished, older].map(({ trials: _t, ...summary }) => summary))
        ),
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => json(finished)),
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}/results', () =>
            json({
                evaluation_id: finished.id,
                cells: [],
                models: EVAL_MODELS.map(({ model_id, name }) => ({
                    model_id,
                    name,
                    n: 3,
                    successes: 3,
                    success_rate: 1,
                    ci_low: 0.4,
                    ci_high: 1,
                    planned: 3,
                    trained_on_set: model_id === 'm-r15',
                    skipped: 0,
                    not_run: 0,
                })),
            })
        )
    );
    await page.goto(`/projects/${PROJECT_ID}/evaluations/e-7dec`);
    await expect(page.getByRole('table', { name: 'Results' })).toBeVisible({ timeout: 20_000 });
    await shoot(page, 'evaluate-results');
});

test('scene-set: Desk twin · held-out seeds', async ({ page, network }) => {
    network.use(
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluations', () => json([]))
    );
    await routeSession(page, sessionState());
    await page.goto(`/projects/${PROJECT_ID}/evaluations/scene-sets/${SCENE_SET.id}`);
    await expect(page.getByRole('textbox', { name: /Model prompt/ })).toBeVisible({ timeout: 20_000 });
    await shoot(page, 'scene-set');
});

const lineage = () => ({
    scene_sets: [{ key: SCENE_SET.id, name: SCENE_SET.name, evaluations: 3, latest_at: '2026-12-07T22:40:00Z' }],
    selected_scene_set: SCENE_SET.id,
    bases: [{ id: 'lerobot/pi05_base', name: 'pi05 base', policy: 'pi05' }],
    nodes: MODELS.map((model) => ({
        model_id: model.id,
        name: model.name,
        version: 1,
        policy: 'pi05',
        created_at: model.created_at,
        parent_model_id: model.parent_model_id,
        dataset_id: null,
        dataset_name: null,
        snapshot_id: null,
        train_steps: null,
        trained_in_studio: false,
        data_mix: null,
        ancestry: model.parent_model_id
            ? { kind: 'parent', parent_model_id: model.parent_model_id }
            : { kind: 'base', base_id: 'lerobot/pi05_base', confirmed: false, confirmed_at: null },
        score:
            model.id === 'm-s26c' || model.id === 'm-r15'
                ? {
                      evaluation_id: 'e-7dec',
                      evaluation_at: '2026-12-07T21:00:00Z',
                      finished: true,
                      finished_early: false,
                      successes: model.id === 'm-s26c' ? 3 : 2,
                      n: 3,
                      planned: 3,
                      trained_on_set: false,
                  }
                : null,
    })),
});

const modelsHandlers = () => [
    ...baseHandlers(),
    http.get('/api/projects/{project_id}/evaluations', () =>
        json(
            [runEvaluation(6), runEvaluation(2, { id: 'e-2240', startedAt: '2026-12-07T22:40:00Z' })].map(
                ({ trials: _t, ...summary }) => summary
            )
        )
    ),
    http.get('/api/projects/{project_id}/models/lineage', () => json(lineage())),
];

test('models: select two, Evaluate 2 models', async ({ page, network }) => {
    network.use(...modelsHandlers());
    await page.goto(`/projects/${PROJECT_ID}/models?set=${SCENE_SET.id}`);
    await expect(page.getByText('pi05 SPS (s26c)').first()).toBeVisible({ timeout: 20_000 });
    for (const name of ['pi05 SPS (s26c)', 'pi05 r15+r25 (8k)']) {
        await page
            .getByRole('checkbox', { name: new RegExp(`Select ${name.replace(/[()+]/g, '.')}`) })
            .click()
            .catch(() => undefined);
    }
    await shoot(page, 'models');
});

test('lineage: pi05 base above its roots, assumed', async ({ page, network }) => {
    network.use(...modelsHandlers());
    await page.goto(`/projects/${PROJECT_ID}/models?view=lineage&set=${SCENE_SET.id}&selected=m-s26c`);
    await expect(page.getByTestId('lineage-tree')).toBeVisible({ timeout: 20_000 });
    await shoot(page, 'lineage');
});

test('datasets: no datasets yet, Evaluation recordings', async ({ page, network }) => {
    const recording = (id: string, at: string, episodes: number) => ({
        dataset: {
            id: `ds-${id}`,
            name: `Eval · Desk twin · ${at}`,
            default_task: '',
            project_id: PROJECT_ID,
            environment_id: 'env-sim',
            kind: 'evaluation',
            read_only: true,
            origin: {
                evaluation_id: id,
                evaluation_started_at: at,
                scene_set_id: SCENE_SET.id,
                scene_set_name: SCENE_SET.name,
                evaluation_deleted: false,
            },
        },
        episodes,
        size_bytes: episodes * 8_000_000,
        status: 'linked',
        evaluation_id: id,
    });
    network.use(
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluation-recordings', () =>
            json([
                recording('e-2240', '2026-12-07T22:40:00Z', 3),
                recording('e-7dec', '2026-12-07T21:00:00Z', 6),
                recording('e-5dec', '2026-12-05T23:10:00Z', 5),
                recording('e-4dec', '2026-12-04T10:43:00Z', 12),
            ])
        )
    );
    await page.goto(`/projects/${PROJECT_ID}/datasets`);
    await expect(page.getByText('No datasets yet')).toBeVisible({ timeout: 20_000 });
    await shoot(page, 'datasets');
});

test('evaluate-setup with ten scenes: three schedule rows, "7 more", Start in view', async ({ page, network }) => {
    const ten = {
        ...SCENE_SET,
        id: 'set-ten',
        scenes: Array.from({ length: 10 }, (_, index) => ({ ...SCENES[index % 3], id: `t${index}` })),
    };
    const body = getMockedDraftBody({
        models: [
            { model_id: 'm-s26c', backend: 'openvino', variant: 'original', device: null },
            { model_id: 'm-r15', backend: 'openvino', variant: 'original', device: null },
        ],
        scenes: { source: 'set', scene_set_id: ten.id },
        environment_id: 'env-sim',
    });
    network.use(
        http.get('/api/projects/{project_id}/scene-sets', () => json([ten])),
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluations', () => json([])),
        http.get('/api/projects/{project_id}/evaluation-drafts/{draft_id}', () =>
            json(getMockedDraft({ id: 'd10', body }))
        ),
        http.put('/api/projects/{project_id}/evaluation-drafts/{draft_id}', async ({ request }) =>
            json(getMockedDraft({ id: 'd10', body: (await request.json()) as never }))
        )
    );
    await page.goto(`/projects/${PROJECT_ID}/evaluations/new?draft=d10`);
    await expect(page.getByRole('button', { name: '7 more' })).toBeVisible({ timeout: 20_000 });
    await expect(page.getByTestId('schedule-row')).toHaveCount(3);
    await expect(page.getByRole('button', { name: 'Start evaluation' })).toBeInViewport({ ratio: 1 });
});
