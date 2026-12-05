import { HttpResponse } from 'msw';

import {
    getMockedImportLineage,
    getMockedLineage,
    LINEAGE_MODEL_IDS as ID,
    IMPORT_PLACEHOLDER_DATASET,
    LINEAGE_EVALUATIONS,
    LINEAGE_MODELS,
} from '../src/test-utils/mocks/mock-lineage';
import { expect, http, test } from './fixtures';

const PROJECT_ID = 'project-1';
/** Set to a folder to keep the screenshots (the evidence of a review), e.g. SCREENS_DIR=~/evidence/screens. */
const SCREENS_DIR = process.env.SCREENS_DIR;

test.beforeEach(async ({ page, network }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.routeWebSocket('**/api/jobs/ws', () => {});
    network.use(
        http.get('/api/settings', () => HttpResponse.json({ hotkeys: { bindings: {} } } as never)),
        http.get('/api/projects/{project_id}', () =>
            HttpResponse.json({ id: PROJECT_ID, name: 'Bucket sort', datasets: [] } as never)
        ),
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
        http.get('/api/projects/{project_id}/models/lineage', ({ request }) =>
            HttpResponse.json(getMockedLineage(new URL(request.url).searchParams.get('evaluation_id')))
        ),
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(LINEAGE_EVALUATIONS)),
        // Nothing else runs: no simulations, jobs or their events (their random mocks raise toasts).
        http.get('/api/simulation', () => HttpResponse.json([] as never)),
        http.get(
            '/api/simulation/events',
            () => new HttpResponse('', { headers: { 'Content-Type': 'text/event-stream' } }) as never
        ),
        http.get('/api/projects/{project_id}/simulations', () => HttpResponse.json([] as never)),
        http.get('/api/jobs', () => HttpResponse.json([] as never))
    );
});

test('lineage at 1440x900: 9 models in 3 generations, one evaluation scored, data-mix bars', async ({ page }) => {
    await page.goto(`/projects/${PROJECT_ID}/models?view=lineage`);
    const tree = page.getByTestId('lineage-tree');
    await expect(tree).toBeVisible({ timeout: 15_000 });

    // Fit shows the whole tree: every model in view, scored from the default evaluation (Real robot · Nov 13).
    for (const [name, id] of Object.entries(ID)) {
        await expect(page.getByTestId(`lineage-node-${id}`), `${name} is in view`).toBeInViewport({ ratio: 1 });
    }
    const chip = (name: string) => page.getByTestId(`lineage-node-${ID[name]}`).getByTestId('score-chip');
    await expect(chip('r17 + real')).toHaveText('9/10 · 90%');
    await expect(chip('sim r20')).toHaveText('—');
    await expect(page.getByText('No parent recorded')).toHaveCount(3);
    await expect(page.getByTestId('lineage-caption')).toContainText('Real robot · Nov 13');

    // Hover one model: its ancestors and descendants stay lit for the screenshot.
    await page.getByTestId(`lineage-node-${ID['sim r17']}`).hover();
    await expect(page.getByTestId(`lineage-node-${ID['sim r20']}`)).toHaveCSS('opacity', '0.16');
    // Nothing floats over the tree: the zoom buttons sit above the top row of pills.
    const tools = await page.getByRole('button', { name: 'Fit' }).boundingBox();
    const pill = await page.getByRole('button', { name: 'Set parent of real 11-20 hf' }).boundingBox();
    expect(pill!.y).toBeGreaterThan(tools!.y + tools!.height);
    if (SCREENS_DIR) {
        await page.screenshot({ path: `${SCREENS_DIR}/lineage-tree-1440x900.png` });
    }
});

test('Set parent picker at 1440x900, for an imported model with no parent recorded', async ({ page }) => {
    await page.goto(`/projects/${PROJECT_ID}/models?view=lineage`);
    await expect(page.getByTestId('lineage-tree')).toBeVisible({ timeout: 15_000 });

    await page.getByRole('button', { name: 'Set parent of real 11-20 hf' }).click();
    const dialog = page.getByRole('dialog', { name: 'Set parent of real 11-20 hf' });
    await expect(dialog).toBeVisible();
    // The list sits in the dialog: typing filters it, and it never covers the buttons.
    await dialog.getByRole('searchbox', { name: 'Parent model' }).fill('real');
    await dialog.getByRole('option', { name: /^real demos/ }).click();
    await expect(dialog.getByRole('option', { name: /^real v2/ })).toBeVisible();
    // Only pi05 models: the ACT model is never offered as the parent of a pi05 one.
    await dialog.getByRole('searchbox', { name: 'Parent model' }).fill('');
    await expect(dialog.getByRole('option')).toHaveCount(7);
    await expect(dialog.getByRole('option', { name: /ACT scratch/ })).toHaveCount(0);
    await dialog.getByRole('searchbox', { name: 'Parent model' }).fill('real');
    for (const name of ['Cancel', 'Save']) {
        await expect(dialog.getByRole('button', { name }), `${name} is in view`).toBeInViewport({ ratio: 1 });
    }
    await page.waitForTimeout(600); // the dialog's open transition, so the screenshot shows it settled
    if (SCREENS_DIR) {
        await page.screenshot({ path: `${SCREENS_DIR}/set-parent-picker-1440x900.png` });
    }
});

test('lineage at 1440x900 with long names and imports linked to a dataset with no episodes', async ({
    page,
    network,
}) => {
    network.use(
        http.get('/api/projects/{project_id}/models/lineage', ({ request }) =>
            HttpResponse.json(getMockedImportLineage(new URL(request.url).searchParams.get('evaluation_id')))
        )
    );
    await page.goto(`/projects/${PROJECT_ID}/models?view=lineage`);
    await expect(page.getByTestId('lineage-tree')).toBeVisible({ timeout: 15_000 });
    for (const [name, id] of Object.entries(ID)) {
        await expect(page.getByTestId(`lineage-node-${id}`), `${name} is in view`).toBeInViewport({ ratio: 1 });
    }

    // Every name stays inside its node: 12 px in from each side of the 176 px box, at the tree's own scale.
    const overflows = await page.evaluate(() =>
        [...document.querySelectorAll<SVGTextElement>('[data-testid="node-name"]')].flatMap((text) => {
            const box = text.parentElement!.querySelector('rect')!.getBBox();
            const name = text.getBBox();
            return name.x + name.width <= box.x + box.width - 12 ? [] : [`${text.textContent} (${name.width} px)`];
        })
    );
    expect(overflows).toEqual([]);
    // Every edge label's text stays inside its pill.
    const labels = await page.evaluate(() =>
        [...document.querySelectorAll<SVGGElement>('[data-testid^="edge-label-"]')].map((group) => {
            const pill = group.querySelector('rect')!.getBBox();
            const text = group.querySelector('text')!.getBBox();
            return {
                text: group.querySelector('text')!.textContent,
                inside: text.x >= pill.x && text.x + text.width <= pill.x + pill.width,
            };
        })
    );
    expect(labels.filter((label) => !label.inside)).toEqual([]);
    expect(labels.map((label) => label.text)).toContain(IMPORT_PLACEHOLDER_DATASET);

    // In the bar's place, and clear of the score chip beside it.
    const imported = page.getByTestId(`lineage-node-${ID['real v2']}`);
    await expect(imported.getByTestId('no-episodes')).toHaveText('No episodes inlinked dataset');
    const clear = await imported.evaluate((node) => {
        const text = node.querySelector('[data-testid="no-episodes"]') as SVGTextElement;
        const chip = node.querySelectorAll('rect')[1].getBBox();
        const box = text.getBBox();
        return box.x + box.width < chip.x;
    });
    expect(clear).toBe(true);

    await page.getByTestId(`lineage-node-${ID['real v2']}`).hover();
    if (SCREENS_DIR) {
        await page.screenshot({ path: `${SCREENS_DIR}/lineage-long-names-no-episodes-1440x900.png` });
    }
});
