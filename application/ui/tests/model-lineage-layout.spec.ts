import { HttpResponse } from 'msw';

import { SchemaLineageNode, SchemaModelLineage } from '../src/api/openapi-spec';
import { getMockedModel } from '../src/test-utils/mocks/mock-model';
import { expect, http, test } from './fixtures';

const PROJECT_ID = 'project-1';
/** Set to a folder to keep the screenshots (the evidence of a review), e.g. SCREENS_DIR=~/evidence/screens. */
const SCREENS_DIR = process.env.SCREENS_DIR;
const BASE = { id: 'lerobot/pi05_base', name: 'pi05 base', policy: 'pi05' };

const json = (body: unknown): never => HttpResponse.json(body as never) as never;

/**
 * 34 pi05 models: 4 roots descending from pi05 base (assumed), each with a chain and a fan of fine-tunes, the way a
 * busy project grows.
 */
const stress = (): SchemaModelLineage => {
    const nodes: SchemaLineageNode[] = [];
    const add = (id: string, name: string, parent: string | null) =>
        nodes.push({
            model_id: id,
            name,
            version: 1,
            policy: 'pi05',
            created_at: `2026-11-${String(1 + (nodes.length % 28)).padStart(2, '0')}T09:00:00Z`,
            parent_model_id: parent,
            dataset_id: null,
            dataset_name: null,
            snapshot_id: null,
            train_steps: parent ? 8000 : null,
            trained_in_studio: parent !== null,
            data_mix: null,
            ancestry: parent
                ? { kind: 'parent', parent_model_id: parent }
                : { kind: 'base', base_id: BASE.id, confirmed: false, confirmed_at: null },
            score: null,
        });
    for (let root = 0; root < 4; root++) {
        add(`r${root}`, `root ${root}`, null);
        add(`r${root}-a`, `r${root} chain a`, `r${root}`);
        add(`r${root}-b`, `r${root} chain b`, `r${root}-a`);
        for (let leaf = 0; leaf < 5; leaf++) {
            add(`r${root}-b-${leaf}`, `r${root} ft ${leaf}`, `r${root}-b`);
        }
    }
    add('x0', 'extra 0', 'r1-b-2');
    add('x1', 'extra 1', 'r1-b-2');
    return { scene_sets: [], selected_scene_set: null, bases: [BASE], nodes };
};

test('lineage with 34 models frames the parent, the selection and its children clear of the inspector', async ({
    page,
    network,
}) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.routeWebSocket('**/api/jobs/ws', () => {});
    const lineage = stress();
    expect(lineage.nodes).toHaveLength(34);
    network.use(
        http.get('/api/settings', () => json({ hotkeys: { bindings: {} } })),
        http.get('/api/projects/{project_id}', () => json({ id: PROJECT_ID, name: 'Bucket sort', datasets: [] })),
        http.get('/api/projects/{project_id}/models', () =>
            json(
                lineage.nodes.map((node) =>
                    getMockedModel({
                        id: node.model_id,
                        name: node.name,
                        policy: 'pi05',
                        parent_model_id: node.parent_model_id ?? null,
                        project_id: PROJECT_ID,
                        available_backends: ['openvino'],
                    })
                )
            )
        ),
        http.get('/api/projects/{project_id}/models/lineage', () => json(lineage)),
        http.get('/api/projects/{project_id}/evaluations', () => json([])),
        http.get('/api/simulation', () => json([])),
        http.get(
            '/api/simulation/events',
            () => new HttpResponse('', { headers: { 'Content-Type': 'text/event-stream' } }) as never
        ),
        http.get('/api/projects/{project_id}/simulations', () => json([])),
        http.get('/api/jobs', () => json([]))
    );

    await page.goto(`/projects/${PROJECT_ID}/models?view=lineage&selected=r1-b-2`);
    await expect(page.getByTestId('lineage-tree')).toBeVisible({ timeout: 20_000 });
    const inspector = page.getByRole('complementary', { name: 'r1 ft 2 details' });
    await expect(inspector).toBeVisible();
    await page.waitForTimeout(800);

    const inspectorBox = await inspector.boundingBox();
    const tree = await page.getByTestId('lineage-tree').boundingBox();
    for (const id of ['r1-b', 'r1-b-2', 'x0', 'x1']) {
        const node = page.getByTestId(`lineage-node-${id}`);
        await expect(node, `${id} is in view`).toBeInViewport({ ratio: 1 });
        const box = await node.boundingBox();
        expect(box && inspectorBox && box.x + box.width <= inspectorBox.x, `${id} is clear of the inspector`).toBe(
            true
        );
        expect(box && tree && box.x >= tree.x && box.y >= tree.y, `${id} is inside the tree`).toBe(true);
    }
    if (SCREENS_DIR) {
        await page.screenshot({ path: `${SCREENS_DIR}/lineage-stress.png` });
    }
});
