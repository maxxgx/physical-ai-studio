import { HttpResponse } from 'msw';

import {
    baseHandlers,
    loadedModel,
    PROJECT_ID,
    routeSession,
    runEvaluation,
    sessionState,
} from './evaluation-fixtures';
import { expect, http, test } from './fixtures';

const json = (body: unknown): never => HttpResponse.json(body as never) as never;

test('Space on a dialog’s Cancel closes the dialog and starts no trial', async ({ page, network }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    const evaluation = runEvaluation(0, { id: 'e-keys' });
    const started: string[] = [];
    network.use(
        ...baseHandlers(),
        http.get('/api/projects/{project_id}/evaluations', () => json([evaluation])),
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => json(evaluation)),
        http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/prepare', () =>
            json({ trial: evaluation.trials?.[0], model: loadedModel('m-s26c') })
        ),
        http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/reset-scene', () =>
            json({ arm: 'moved', moved_s: 1, objects: 'seed' })
        ),
        http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/start', ({ params }) => {
            started.push(String(params.index));
            return json({ ...evaluation.trials?.[0], status: 'running' });
        })
    );
    await routeSession(page, sessionState({ model: loadedModel('m-s26c') }));
    await page.goto(`/projects/${PROJECT_ID}/evaluations/e-keys/run`);

    await page.getByRole('button', { name: /Reset/ }).click({ timeout: 20_000 });
    await expect(page.getByRole('button', { name: /^Start trial 01/ })).toBeEnabled();

    await page.getByRole('button', { name: 'More' }).click();
    await page.getByRole('menuitem', { name: 'Finish early…' }).click();
    const dialog = page.getByRole('alertdialog');
    await dialog.getByRole('button', { name: 'Cancel' }).focus();
    await page.keyboard.press('Space');

    await expect(dialog).toBeHidden();
    await page.waitForTimeout(500);
    expect(started).toEqual([]);

    // With nothing open, Space starts the ready trial.
    await page.keyboard.press('Space');
    await expect.poll(() => started).toEqual(['0']);
});
