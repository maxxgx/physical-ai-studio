import { rs } from '@rstest/core';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import {
    getMockedLineage,
    LINEAGE_MODEL_IDS as ID,
    LINEAGE_EVALUATIONS,
    LINEAGE_MODELS,
} from '../../../test-utils/mocks/mock-lineage';
import { render } from '../../../test-utils/render';
import { layoutLineage, NODE_HEIGHT, NODE_WIDTH } from './lineage-layout';
import { LineageView } from './lineage-view';

/** Where the tree draws at 100 % before it is measured (jsdom has no layout): the fit's padding. */
const ORIGIN = { x: 30, y: 64 };

const mockApi = () => {
    const requests: { path: string; body: unknown }[] = [];
    server.use(
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(LINEAGE_EVALUATIONS)),
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
        http.get('/api/projects/{project_id}/models/lineage', ({ request }) =>
            HttpResponse.json(getMockedLineage(new URL(request.url).searchParams.get('scene_set')))
        ),
        http.put('/api/models/{model_id}/base', async ({ request, params }) => {
            const body = await request.json();
            requests.push({ path: `base ${params.model_id}`, body });
            const node = getMockedLineage().nodes.find((item) => item.model_id === params.model_id);
            return HttpResponse.json(node as never);
        }),
        http.put('/api/models/{model_id}/parent', async ({ request, params }) => {
            const body = await request.json();
            requests.push({ path: `parent ${params.model_id}`, body });
            return HttpResponse.json(LINEAGE_MODELS.find((model) => model.id === params.model_id) as never);
        })
    );
    return requests;
};

const renderView = (props: { selectedId?: string } = {}) =>
    render(<LineageView onOpen={rs.fn()} {...props} />, {
        route: '/projects/project-1/models',
        path: '/projects/:project_id/models',
    });

/** A point in the middle of ``id``'s node, in the page's coordinates. */
const centreOf = (id: string) => {
    const lineage = getMockedLineage();
    const node = layoutLineage(lineage.nodes, lineage.bases).nodes.get(id);
    if (node === undefined) {
        throw new Error(`no node ${id}`);
    }
    return { clientX: ORIGIN.x + node.x + NODE_WIDTH / 2, clientY: ORIGIN.y + node.y + NODE_HEIGHT / 2 };
};

const dragHandle = (from: string, to: string) => {
    const tree = screen.getByTestId('lineage-tree');
    fireEvent.pointerDown(screen.getByTestId(`handle-${from}`), { pointerId: 1, ...centreOf(from) });
    fireEvent.pointerMove(tree, { pointerId: 1, ...centreOf(to) });
};

describe('LineageView', () => {
    afterEach(() => {
        rs.unstubAllGlobals();
    });

    it('draws pi05 base above the models that descend from it, assumed until confirmed', async () => {
        mockApi();
        renderView();

        expect(await screen.findByTestId('lineage-base-lerobot/pi05_base')).toHaveTextContent('pi05 base');
        // Three roots assumed; real 11-20 hf was confirmed by hand and has no tag.
        expect(screen.getAllByRole('button', { name: /descends from pi05 base/ })).toHaveLength(3);
        expect(screen.queryByTestId(`assumed-${ID['real 11-20 hf']}`)).not.toBeInTheDocument();
        // No mix bar, legend or caption: the composition is in the inspector, in words.
        expect(screen.queryByTestId('mix-sim_teleop')).not.toBeInTheDocument();
        expect(screen.queryByText(/Bar:/)).not.toBeInTheDocument();
    });

    it('confirms an assumed base with one click, never as a parent, and undoes it with Undo and Ctrl+Z', async () => {
        const user = userEvent.setup();
        const requests = mockApi();
        renderView();

        await user.click(await screen.findByRole('button', { name: 'Confirm sim r17 descends from pi05 base' }));
        await waitFor(() => expect(requests).toEqual([{ path: `base ${ID['sim r17']}`, body: { confirmed: true } }]));
        expect(await screen.findByRole('status')).toHaveTextContent('sim r17 confirmed from pi05 base');

        await user.click(screen.getByRole('button', { name: 'Undo' }));
        await waitFor(() =>
            expect(requests.at(-1)).toEqual({ path: `base ${ID['sim r17']}`, body: { confirmed: false } })
        );

        await user.click(screen.getByRole('button', { name: 'Confirm real demos descends from pi05 base' }));
        await waitFor(() => expect(requests).toHaveLength(3));
        await user.keyboard('{Control>}z{/Control}');
        await waitFor(() =>
            expect(requests.at(-1)).toEqual({ path: `base ${ID['real demos']}`, body: { confirmed: false } })
        );
        expect(requests.some(({ path }) => path.startsWith('parent'))).toBe(false);
    });

    it('reparents by dragging the top handle onto the new parent, and undoes it', async () => {
        const user = userEvent.setup();
        const requests = mockApi();
        renderView();
        await screen.findByTestId(`handle-${ID['real v2']}`);

        dragHandle(ID['real v2'], ID['sim r20']);
        expect(screen.getByTestId('drop-outcome')).toHaveTextContent('Parent: sim r20');
        fireEvent.pointerUp(screen.getByTestId('lineage-tree'), { pointerId: 1, ...centreOf(ID['sim r20']) });

        await waitFor(() =>
            expect(requests).toEqual([{ path: `parent ${ID['real v2']}`, body: { parent_model_id: ID['sim r20'] } }])
        );
        await user.click(await screen.findByRole('button', { name: 'Undo' }));
        await waitFor(() =>
            expect(requests.at(-1)).toEqual({
                path: `parent ${ID['real v2']}`,
                body: { parent_model_id: ID['real demos'] },
            })
        );
    });

    it('refuses a drop on a descendant ("Would loop") or on another policy, and sends nothing', async () => {
        const requests = mockApi();
        renderView();
        await screen.findByTestId(`handle-${ID['sim r17']}`);

        dragHandle(ID['sim r17'], ID['r17 + dagger']);
        expect(screen.getByTestId('drop-outcome')).toHaveTextContent('Would loop');
        fireEvent.pointerUp(screen.getByTestId('lineage-tree'), { pointerId: 1 });

        dragHandle(ID['sim r20'], ID['ACT scratch']);
        expect(screen.getByTestId('drop-outcome')).toHaveTextContent('Other policy');
        fireEvent.pointerUp(screen.getByTestId('lineage-tree'), { pointerId: 1 });

        await new Promise((resolve) => setTimeout(resolve, 50));
        expect(requests).toEqual([]);
    });

    it("lights the selected family's edges with travelling light, and keeps them still under reduced motion", async () => {
        mockApi();
        const { unmount } = renderView({ selectedId: ID['sim r17'] });

        await screen.findByTestId(`edge-${ID['r17 + dagger']}`);
        expect(screen.getByTestId(`edge-${ID['r17 + dagger']}`)).toHaveAttribute('data-flow', 'true');
        unmount();

        rs.stubGlobal('matchMedia', (query: string) => ({
            matches: query.includes('reduce'),
            media: query,
            addListener: () => undefined,
            removeListener: () => undefined,
            addEventListener: () => undefined,
            removeEventListener: () => undefined,
        }));
        renderView({ selectedId: ID['sim r17'] });
        await screen.findByTestId(`edge-${ID['r17 + dagger']}`);
        expect(document.querySelector('[data-flow="true"]')).toBeNull();
    });

    it('opens an inspector on the selection: its parent, scores by set, and Evaluate vs the parent', async () => {
        mockApi();
        renderView({ selectedId: ID['r17 + dagger'] });

        const inspector = await screen.findByRole('complementary', { name: 'r17 + dagger details' });
        expect(within(inspector).getByRole('button', { name: 'sim r17' })).toBeInTheDocument();
        expect(within(inspector).getByText('77% sim · 23% runs')).toBeInTheDocument();
        await waitFor(() => expect(within(inspector).getByText('Desk twin · 30 seeds')).toBeInTheDocument());
        expect(within(inspector).getByRole('button', { name: 'Evaluate vs sim r17' })).toBeInTheDocument();
    });

    it('shows why the lineage did not load, and loads it on Retry', async () => {
        const user = userEvent.setup();
        let fail = true;
        mockApi();
        server.use(
            http.get('/api/projects/{project_id}/models/lineage', () =>
                fail
                    ? (HttpResponse.json({ message: 'boom' } as never, { status: 500 }) as never)
                    : HttpResponse.json(getMockedLineage())
            )
        );
        renderView();

        expect(await screen.findByTestId('lineage-error')).toHaveTextContent('boom');
        fail = false;
        await user.click(screen.getByRole('button', { name: 'Retry' }));
        expect(await screen.findByTestId('lineage-tree')).toBeInTheDocument();
    });
});
