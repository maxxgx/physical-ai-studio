import { type Locator } from '@playwright/test';
import { HttpResponse } from 'msw';

import { getMockedLiveTrial } from '../src/test-utils/mocks/mock-evaluation';
import {
    baseHandlers,
    LABELS,
    loadedModel,
    PROJECT_ID,
    routeImages,
    routeSession,
    runEvaluation,
    sessionState,
} from './evaluation-fixtures';
import { expect, http, test } from './fixtures';

const json = (body: unknown): never => HttpResponse.json(body as never) as never;

for (const running of [true, false]) {
    test(`run page at 1440x900 keeps everything it needs in view, no Timeout chip (${running ? 'running' : 'between'})`, async ({
        page,
        network,
    }) => {
        await page.setViewportSize({ width: 1440, height: 900 });
        const startedAt = new Date().toISOString();
        const base = runEvaluation(3);
        const evaluation = running
            ? {
                  ...base,
                  trials: base.trials?.map((trial) =>
                      trial.index === 3
                          ? { ...trial, status: 'running' as const, attempt: 1, started_at: startedAt }
                          : trial
                  ),
                  live: getMockedLiveTrial({
                      index: 3,
                      phase: 'running',
                      since: startedAt,
                      control_acked_at: startedAt,
                  }),
              }
            : base;
        network.use(
            ...baseHandlers(),
            http.get('/api/projects/{project_id}/evaluations', () => json([evaluation])),
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => json(evaluation)),
            http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/prepare', () =>
                json({ trial: evaluation.trials?.[3], model: loadedModel('m-s26c') })
            )
        );
        await routeSession(page, sessionState({ model: loadedModel('m-s26c') }));
        await page.goto(`/projects/${PROJECT_ID}/evaluations/${evaluation.id}/run`);

        const inView = (name: string, locator: Locator) =>
            expect(locator, `${name} is wholly in view`).toBeInViewport({ ratio: 1 });
        if (running) {
            await inView('Stop trial', page.getByRole('button', { name: /Stop trial/ }));
            await inView('Success', page.getByRole('button', { name: /Success/ }));
            await inView('Fail', page.getByRole('button', { name: /Fail/ }));
            const labels = page.getByRole('group', { name: 'Labels' });
            for (const label of LABELS.filter(({ builtin }) => !builtin)) {
                await inView(label.name, labels.getByRole('button', { name: new RegExp(`^${label.name}`) }));
            }
            await expect(labels.getByRole('button', { name: /^Timeout/ })).toHaveCount(0);
        } else {
            await inView('Start', page.getByRole('button', { name: /^Start trial 04/ }));
            await inView('saved bar', page.getByTestId('saved-bar'));
        }
        await inView('trial queue', page.getByTestId('queue-01'));
        expect(await page.evaluate(() => document.scrollingElement?.scrollTop ?? 0)).toBe(0);
    });
}

test('a finished evaluation opened directly keeps both side tiles at full width, a photo-less scene a quiet placeholder', async ({
    page,
    network,
}) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    const base = runEvaluation(6);
    const evaluation = {
        ...base,
        // The last scene was saved without a photo (a prompt-only scene).
        scenes: base.scenes.map((scene, index) => (index === 2 ? { ...scene, photo: null } : scene)),
    };
    network.use(
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluations', () => json([evaluation])),
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => json(evaluation))
    );
    await routeSession(page, sessionState({ model: loadedModel('m-s26c') }));
    await page.goto(`/projects/${PROJECT_ID}/evaluations/${evaluation.id}/run`);
    await expect(page.getByRole('heading', { name: /trials scored|of 6 scored/ })).toBeVisible({ timeout: 20_000 });

    const tile = page.getByTestId('scene-photo-tile');
    await expect(tile).toContainText('No photo for scene 3');
    await expect(tile).not.toContainText('Scene 3 photo');
    const box = await tile.boundingBox();
    expect(box?.width ?? 0).toBeGreaterThan(200);
    expect(Math.abs((box?.width ?? 0) / (box?.height ?? 1) - 4 / 3)).toBeLessThan(0.05);
});

test("the photo's camera is the large one, every camera shows its own frame's edges from the start, and each chip has Align", async ({
    page,
    network,
}) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    const base = runEvaluation(3);
    // The wrist camera is listed first, as on the OpenArm; the photo was taken with the overview camera, and the
    // gripper camera's frame with it.
    const evaluation = {
        ...base,
        scenes: base.scenes.map((scene) => ({
            ...scene,
            photo_camera: 'overview',
            camera_photos: { overview: scene.photo ?? '', gripper: 'pw' },
        })),
    };
    network.use(
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluations', () => json([evaluation])),
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => json(evaluation))
    );
    const state = sessionState({ model: loadedModel('m-s26c') });
    const cameras = state.environment?.cameras ?? [];
    await routeSession(page, {
        ...state,
        environment: state.environment ? { ...state.environment, cameras: [...cameras].reverse() } : null,
    });
    await routeImages(page);
    await page.goto(`/projects/${PROJECT_ID}/evaluations/${evaluation.id}/run`);

    const main = page.getByTestId('stage-main');
    const gripper = page.getByTestId('camera-tile-gripper');
    await expect(main).toContainText('overview', { timeout: 20_000 });
    await expect(main.getByRole('button', { name: 'Align overview' })).toBeVisible();
    await expect(gripper.getByRole('button', { name: 'Align gripper' })).toBeVisible();
    await expect(main.getByTestId('camera-alignment-overlay')).toBeVisible();
    await expect(gripper.getByTestId('camera-alignment-overlay')).toBeVisible();
    const box = await main.boundingBox();
    expect(Math.abs((box?.width ?? 0) / (box?.height ?? 1) - 4 / 3)).toBeLessThan(0.05);
    if (process.env.SHOTS_DIR) {
        await page.waitForTimeout(1500);
        await page.screenshot({ path: `${process.env.SHOTS_DIR}/run-stage-chip-align.png` });
    }

    // Opening Align from a camera's dark chip shows the shared popover (Edges selected) and changes all cameras.
    await main.getByRole('button', { name: 'Align overview' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toBeVisible();
    await expect(dialog.getByRole('button', { name: 'Edges' })).toHaveAttribute('aria-pressed', 'true');
    if (process.env.SHOTS_DIR) {
        await page.screenshot({ path: `${process.env.SHOTS_DIR}/run-stage-chip-align-open.png` });
    }
    await page.keyboard.press('Escape');
    await expect(dialog).toHaveCount(0);

    await page.keyboard.press('c');
    await expect(page.getByTestId('camera-alignment-overlay')).toHaveCount(0);
    await page.keyboard.press('c');
    await expect(page.getByTestId('camera-alignment-overlay')).toHaveCount(2);
});
