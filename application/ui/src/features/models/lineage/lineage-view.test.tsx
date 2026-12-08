import { rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { createQueryClient } from '../../../query-client/query-client';
import {
    getMockedImportLineage,
    getMockedLineage,
    LINEAGE_MODEL_IDS as ID,
    IMPORT_PLACEHOLDER_DATASET,
    LINEAGE_EVALUATIONS,
    LINEAGE_MODELS,
    LONG_NAMES,
} from '../../../test-utils/mocks/mock-lineage';
import { render } from '../../../test-utils/render';
import { evaluationInvalidates } from '../../evaluations/api';
import { LineageView } from './lineage-view';

const mockApi = () => {
    const asked: (string | null)[] = [];
    server.use(
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(LINEAGE_EVALUATIONS)),
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
        http.get('/api/projects/{project_id}/models/lineage', ({ request }) => {
            const evaluationId = new URL(request.url).searchParams.get('scene_set');
            asked.push(evaluationId);
            return HttpResponse.json(getMockedLineage(evaluationId));
        })
    );
    return asked;
};

const renderView = (onOpen = rs.fn(), queryClient = createQueryClient()) =>
    render(<LineageView onOpen={onOpen} />, {
        route: '/projects/project-1/models',
        path: '/projects/:project_id/models',
        queryClient,
    });

describe('LineageView', () => {
    it('draws the data-mix bar from the episode counts', async () => {
        mockApi();
        renderView();
        const node = await screen.findByTestId(`lineage-node-${ID['r17 + real']}`);
        // 300 sim, 60 real, 40 model, 20 unknown of 420 episodes, over a 76 px bar.
        const width = (key: string) => Number(within(node).getByTestId(`mix-${key}`).getAttribute('width'));
        expect(width('sim_teleop')).toBeCloseTo((76 * 300) / 420 - 1, 0);
        expect(width('real_teleop')).toBeCloseTo((76 * 60) / 420 - 1, 0);
        expect(width('model')).toBeCloseTo((76 * 40) / 420 - 1, 0);
        expect(width('unknown')).toBeCloseTo((76 * 20) / 420 - 1, 0);
        // Only sim demos: one part.
        const sim = screen.getByTestId(`lineage-node-${ID['sim r20']}`);
        expect(within(sim).queryByTestId('mix-real_teleop')).not.toBeInTheDocument();
    });

    it("says a linked dataset has no episodes in the bar's place, and which dataset it is, apart from an unknown mix", async () => {
        server.use(
            http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(LINEAGE_EVALUATIONS)),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
            http.get('/api/projects/{project_id}/models/lineage', ({ request }) =>
                HttpResponse.json(getMockedImportLineage(new URL(request.url).searchParams.get('scene_set')))
            )
        );
        renderView();
        const imported = await screen.findByTestId(`lineage-node-${ID['real v2']}`);
        expect(within(imported).getByTestId('no-episodes')).toHaveTextContent('No episodes inlinked dataset');
        expect(within(imported).queryByTestId(/^mix-/)).not.toBeInTheDocument();
        const tip = imported.querySelector('title')?.textContent ?? '';
        expect(tip).toContain(`linked dataset: ${IMPORT_PLACEHOLDER_DATASET} · imported`);
        expect(tip).toContain(`data: no episodes in its linked dataset “${IMPORT_PLACEHOLDER_DATASET}”`);
        expect(imported).toHaveAttribute('aria-label', expect.stringContaining('no episodes in its linked dataset'));

        // Tags it cannot read: the empty track stays, and the tooltip says the composition is unknown.
        const unknown = screen.getByTestId(`lineage-node-${ID['sim r20']}`);
        expect(within(unknown).queryByTestId('no-episodes')).not.toBeInTheDocument();
        expect(unknown.querySelector('title')).toHaveTextContent('data: composition unknown');
    });

    it('fits long names: a font step smaller first, then cut in the middle, the full name in the tooltip', async () => {
        server.use(
            http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(LINEAGE_EVALUATIONS)),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
            http.get('/api/projects/{project_id}/models/lineage', ({ request }) =>
                HttpResponse.json(getMockedImportLineage(new URL(request.url).searchParams.get('scene_set')))
            )
        );
        renderView();
        const nameOf = (id: string) => within(screen.getByTestId(`lineage-node-${id}`)).getByTestId('node-name');

        await screen.findByTestId(`lineage-node-${ID['r17 + dagger']}`);
        const smaller = nameOf(ID['r17 + dagger']);
        expect(smaller).toHaveTextContent(LONG_NAMES['r17 + dagger']);
        expect(smaller).toHaveStyle({ fontSize: '14px' });
        expect(nameOf(ID['sim r17'])).toHaveStyle({ fontSize: '17px' });

        const cut = nameOf(ID['r17 + real']);
        expect(cut.textContent).toMatch(/^bucket v2.*….*final\)$/);
        expect(cut.textContent).not.toBe(LONG_NAMES['r17 + real']);
        const node = screen.getByTestId(`lineage-node-${ID['r17 + real']}`);
        expect(node.querySelector('title')).toHaveTextContent(LONG_NAMES['r17 + real']);

        // The edge into an import linked to the placeholder: its whole name, a step smaller, the full one as title.
        const edge = screen.getByTestId(`edge-label-${ID['real v2']}`);
        expect(edge.querySelector('text')).toHaveTextContent(IMPORT_PLACEHOLDER_DATASET);
        expect(edge.querySelector('title')).toHaveTextContent(IMPORT_PLACEHOLDER_DATASET);
        // A longer dataset name and its steps: the name is cut in the middle, the steps stay whole.
        const long = screen.getByTestId(`edge-label-${ID['sim r20']}`);
        expect(long.querySelector('text')?.textContent).toMatch(/^bucket sim.*….* · 16k$/);
        expect(long.querySelector('title')).toHaveTextContent('bucket sim r20 · held-out seeds 2026-12-05 · 16k');
    });

    it('opens a clicked model', async () => {
        const user = userEvent.setup();
        const onOpen = rs.fn();
        mockApi();
        renderView(onOpen);

        await user.click(await screen.findByTestId(`lineage-node-${ID['real v2']}`));
        expect(onOpen).toHaveBeenCalledWith(ID['real v2']);
    });

    it('offers Set parent on a root and saves the picked parent', async () => {
        const user = userEvent.setup();
        let body: unknown;
        mockApi();
        server.use(
            http.put('/api/models/{model_id}/parent', async ({ request, params }) => {
                body = { model_id: params.model_id, ...((await request.json()) as object) };
                return HttpResponse.json(LINEAGE_MODELS[0]);
            })
        );
        renderView();
        await screen.findByTestId(`lineage-node-${ID['real 11-20 hf']}`);
        expect(screen.getAllByText(/No parent recorded/)).toHaveLength(3);

        await user.click(screen.getByRole('button', { name: 'Set parent of real 11-20 hf' }));
        const dialog = await screen.findByRole('dialog');
        await user.click(within(dialog).getByRole('option', { name: /^real demos/ }));
        await user.click(within(dialog).getByRole('button', { name: 'Save' }));

        await waitFor(() => expect(body).toEqual({ model_id: ID['real 11-20 hf'], parent_model_id: ID['real demos'] }));
    });

    it('shows why the lineage did not load, and loads it on Retry', async () => {
        const user = userEvent.setup();
        mockApi();
        let fail = true;
        server.use(
            http.get('/api/projects/{project_id}/models/lineage', ({ request }) =>
                fail
                    ? HttpResponse.json({ message: 'database is locked', error_code: 'boom' } as never, { status: 500 })
                    : HttpResponse.json(getMockedLineage(new URL(request.url).searchParams.get('scene_set')))
            )
        );
        renderView();

        expect(await screen.findByText(/The lineage could not be loaded: database is locked/)).toBeInTheDocument();
        fail = false;
        await user.click(screen.getByRole('button', { name: 'Retry' }));
        expect(await screen.findByTestId(`lineage-node-${ID['sim r17']}`)).toBeInTheDocument();
        expect(screen.queryByTestId('lineage-error')).not.toBeInTheDocument();
    });

    it('is read again when a trial is scored', async () => {
        mockApi();
        const queryClient = createQueryClient();
        renderView(rs.fn(), queryClient);
        await screen.findByTestId(`lineage-node-${ID['sim r17']}`);
        const lineage = () =>
            queryClient.getQueryCache().findAll({ queryKey: ['get', '/api/projects/{project_id}/models/lineage'] });
        expect(lineage().length).toBeGreaterThan(0);

        for (const queryKey of evaluationInvalidates('project-1', 'evaluation-real-1113')) {
            await queryClient.invalidateQueries({ queryKey, refetchType: 'none' });
        }
        // Every view of it, whichever evaluation it was scored from.
        expect(lineage().every((query) => query.state.isInvalidated)).toBe(true);
    });

    it('calls the bar a composition, not what the model trained on', async () => {
        mockApi();
        renderView();
        await screen.findByTestId(`lineage-node-${ID['sim r17']}`);
        expect(screen.getByText(/training snapshot \(validation included\) or linked dataset now/)).toBeInTheDocument();
        expect(screen.getByText(/not what it trained on/)).toBeInTheDocument();
    });
});
