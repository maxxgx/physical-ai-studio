import { type Locator } from '@playwright/test';
import { HttpResponse } from 'msw';

import { SchemaEvaluation, SchemaSessionState } from '../src/api/openapi-spec';
import { getMockedEvaluation, getMockedEvaluationTrial, getMockedScene } from '../src/test-utils/mocks/mock-evaluation';
import { expect, http, test } from './fixtures';

const PROJECT_ID = 'b8b28d4f-e78f-48ad-afb8-03d060178a3c';
const EVALUATION_ID = 'evaluation-1';
/** Set to a folder to keep the screenshots (the evidence of a review), e.g. SCREENS_DIR=~/evidence/screens. */
const SCREENS_DIR = process.env.SCREENS_DIR;

const LABEL_NAMES = ['Slip', 'Regrasp', 'Wrong box', 'Dropped', 'Human touch', 'Wrong object', 'Collision'];
const COLORS = ['blue', 'orange', 'purple', 'teal', 'red', 'green', 'yellow'] as const;
const KEYS = ['d', 'g', 'w', 'x', 'h', 'o', 'c'];

/** Eight labels: seven of the operator's (with keys) and Timeout, which the run screen never offers as a chip. */
const LABELS = [
    ...LABEL_NAMES.map((name, index) => ({
        id: `label-${index}`,
        name,
        color: COLORS[index],
        key: KEYS[index],
        builtin: null,
    })),
    { id: 'label-timeout', name: 'Timeout', color: 'gray' as const, key: null, builtin: 'timeout' as const },
];

const now = () => new Date().toISOString();

const evaluationWith = (running: boolean): SchemaEvaluation =>
    getMockedEvaluation({
        id: EVALUATION_ID,
        project_id: PROJECT_ID,
        labels: LABELS,
        scenes: [getMockedScene({ id: 's1', name: 'S1 · battery' }), getMockedScene({ id: 's2', name: 'S2 · CPU' })],
        trials: Array.from({ length: 8 }, (_, index) => {
            const model_id = index % 2 === 0 ? 'model-a' : 'model-b';
            const scene_id = index < 4 ? 's1' : 's2';
            if (index < 2) {
                return getMockedEvaluationTrial({
                    index,
                    model_id,
                    scene_id,
                    status: 'scored',
                    result: index === 0 ? 'success' : 'fail',
                    label_ids: index === 0 ? [] : ['label-0', 'label-timeout'],
                    attempt: 1,
                    started_at: now(),
                    ended_at: now(),
                });
            }
            if (index === 2 && running) {
                return getMockedEvaluationTrial({
                    index,
                    model_id,
                    scene_id,
                    status: 'running',
                    attempt: 1,
                    label_ids: ['label-0', 'label-1'],
                    started_at: now(),
                });
            }
            return getMockedEvaluationTrial({ index, model_id, scene_id });
        }),
    });

const sessionState = (running: boolean): SchemaSessionState => ({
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
    control: running ? ({ type: 'model', task: 'pick', hz: 30 } as never) : { type: 'teleop', hz: 30, grace_s: 0 },
    dataset: {
        dataset_id: 'dataset-eval',
        name: 'Eval',
        fps: 30,
        fps_fixed: false,
        is_recording: running,
        episodes_recorded: 2,
    },
    model: { model_id: 'model-a', name: 'F2', backend: 'openvino', device: 'GPU', tasks: [], variant: 'original' },
});

for (const running of [true, false]) {
    const phase = running ? 'running' : 'reset';
    test(`run screen at 1440x900 keeps S, F, Abort, the saved trial and 7 labels in view, no Timeout chip (${phase})`, async ({
        page,
        network,
    }, testInfo) => {
        await page.setViewportSize({ width: 1440, height: 900 });
        await page.routeWebSocket('**/api/jobs/ws', () => {});
        await page.routeWebSocket(/\/api\/projects\/[^/]+\/runtime\/ws/, (socket) => {
            socket.send(JSON.stringify({ type: 'state', data: sessionState(running) }));
            socket.onMessage((message) => {
                const command = JSON.parse(String(message)) as { request_id: string };
                socket.send(JSON.stringify({ type: 'ack', request_id: command.request_id, ok: true }));
            });
        });
        network.use(
            http.get('/api/settings', () => HttpResponse.json({ hotkeys: { bindings: {} } } as never)),
            http.get('/api/projects/{project_id}', () =>
                HttpResponse.json({ id: PROJECT_ID, name: 'Bucket sort', datasets: [] } as never)
            ),
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () =>
                HttpResponse.json(evaluationWith(running))
            ),
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}/results', () =>
                HttpResponse.json({ evaluation_id: EVALUATION_ID, cells: [], models: [] })
            ),
            http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json([])),
            http.get('/api/projects/{project_id}/robots/{robot_id}', () =>
                HttpResponse.json({ id: 'robot-1', name: 'reBot', type: 'reBotB601_Follower' } as never)
            ),
            http.get('/api/robots/catalog', () => HttpResponse.json([{ type: 'reBotB601_Follower' }] as never)),
            // Nothing else runs: no simulations, jobs or their events (their random mocks raise toasts).
            http.get('/api/simulation', () => HttpResponse.json([] as never)),
            http.get(
                '/api/simulation/events',
                () => new HttpResponse('', { headers: { 'Content-Type': 'text/event-stream' } }) as never
            ),
            http.get('/api/projects/{project_id}/simulations', () => HttpResponse.json([] as never)),
            http.get('/api/jobs', () => HttpResponse.json([] as never))
        );

        await page.goto(`/projects/${PROJECT_ID}/evaluate?evaluation=${EVALUATION_ID}`);
        const success = page.getByRole('button', { name: /^S\s*Success$/ });
        const fail = page.getByRole('button', { name: /^F\s*Fail$/ });
        const abort = page.getByRole('button', { name: /Abort · not scored/ });
        await expect(success).toBeVisible({ timeout: 15_000 });
        if (running) {
            await expect(page.getByText('Recording episode')).toBeVisible();
        } else {
            await expect(page.getByText('#02 saved · Fail · Slip, Timeout')).toBeVisible();
        }

        if (SCREENS_DIR) {
            await page.screenshot({ path: `${SCREENS_DIR}/run-${running ? 'running' : 'reset'}-1440x900.png` });
        }
        // Wholly in view, and not clipped by a scrolling container on the way: no scrolling to reach them.
        const inView = (name: string, locator: Locator) =>
            expect(locator, `${name} is wholly in view`).toBeInViewport({ ratio: 1 });
        await inView('Success', success);
        await inView('Fail', fail);
        await inView('Abort', abort);
        await inView('#02 saved · Edit / note', page.getByRole('button', { name: 'Edit / note: trial 02' }));
        if (running) {
            // While a trial runs, every label is one tap away; Timeout is not: only the time limit adds it.
            const region = page.getByRole('region', { name: 'End the trial' });
            for (const name of LABEL_NAMES) {
                await inView(name, region.getByRole('button', { name: new RegExp(`^${name}`) }));
            }
            await expect(region.getByRole('button', { name: /^Timeout/ })).toHaveCount(0);
        }
        // Nothing scrolls the page to reach them.
        expect(await page.evaluate(() => document.scrollingElement?.scrollTop ?? 0)).toBe(0);

        const shot = await page.screenshot({ fullPage: false });
        await testInfo.attach(`run-${running ? 'running' : 'reset'}-1440x900`, {
            body: shot,
            contentType: 'image/png',
        });
    });
}
