import { rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { createQueryClient } from '../../query-client/query-client';
import {
    getMockedLineage,
    LINEAGE_MODEL_IDS as ID,
    LINEAGE_EVALUATIONS,
    LINEAGE_MODELS,
} from '../../test-utils/mocks/mock-lineage';
import { getMockedModelDetailResponse } from '../../test-utils/mocks/mock-model-detail-response';
import { render } from '../../test-utils/render';
import { ModelsPage } from './models-page';

rs.mock('react-use-websocket', () => ({ default: () => ({ readyState: 1 }) }));

class FakeWebSocket extends EventTarget {
    readyState = 1;
    close() {}
    send() {}
}

class ImmediatelyClosingEventSource extends EventTarget {
    onmessage: ((event: { data: string }) => void) | null = null;
    onerror: (() => void) | null = null;
    constructor() {
        super();
        queueMicrotask(() => this.onmessage?.({ data: 'DONE' }));
    }
    close() {}
}

const mockApi = () =>
    server.use(
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
        http.get('/api/projects/{project_id}/models/lineage', ({ request }) =>
            HttpResponse.json(getMockedLineage(new URL(request.url).searchParams.get('scene_set')))
        ),
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(LINEAGE_EVALUATIONS)),
        http.get('/api/jobs', () => HttpResponse.json([])),
        http.get('/api/dataset/{dataset_id}', () => HttpResponse.error()),
        http.get('/api/projects/{project_id}/environments/{environment_id}', () => HttpResponse.error()),
        http.get('/api/models/{model_id}', ({ params }) =>
            HttpResponse.json(
                getMockedModelDetailResponse({ model: LINEAGE_MODELS.find((model) => model.id === params.model_id) })
            )
        )
    );

const renderPage = (search = '') =>
    render(<ModelsPage />, {
        route: `/projects/project-1/models${search}`,
        path: '/projects/:project_id/models',
    });

describe('ModelsPage - Lineage', () => {
    beforeEach(() => {
        rs.stubGlobal('WebSocket', FakeWebSocket);
        rs.stubGlobal('EventSource', ImmediatelyClosingEventSource);
    });
    afterEach(() => {
        rs.unstubAllGlobals();
    });

    it('opens on the Lineage view from a link; a clicked node opens its inspector, which shows it in the List', async () => {
        const user = userEvent.setup();
        mockApi();
        renderPage('?view=lineage');

        expect(await screen.findByRole('radio', { name: 'Lineage', checked: true })).toBeInTheDocument();
        await user.click(await screen.findByTestId(`lineage-node-${ID['real v2']}`));
        const inspector = await screen.findByRole('complementary', { name: 'real v2 details' });
        await user.click(within(inspector).getByRole('button', { name: 'Show in list' }));

        expect(await screen.findByRole('radio', { name: 'List', checked: true })).toBeInTheDocument();
        // The row of the model is open on its overview: its path from the root.
        const path = await screen.findByLabelText('Lineage');
        expect(within(path).getByText('real demos')).toBeInTheDocument();
    });

    it('shares the scene set scores come from between the List and the Lineage (?set=)', async () => {
        const user = userEvent.setup();
        const asked: (string | null)[] = [];
        mockApi();
        server.use(
            http.get('/api/projects/{project_id}/models/lineage', ({ request }) => {
                const set = new URL(request.url).searchParams.get('scene_set');
                asked.push(set);
                return HttpResponse.json(getMockedLineage(set));
            })
        );
        renderPage('?set=set-sim');

        await waitFor(() => expect(screen.getByTestId(ID['r17 + dagger'])).toHaveTextContent('30/30'), {
            timeout: 5000,
        });
        await user.click(screen.getByRole('radio', { name: 'Lineage' }));
        const node = await screen.findByTestId(`lineage-node-${ID['r17 + dagger']}`);
        expect(within(node).getByTestId('score-chip')).toHaveTextContent('30/30');
        expect(asked.every((set) => set === 'set-sim')).toBe(true);
        expect(screen.getByRole('button', { name: /Scores/ })).toHaveTextContent('Desk twin · 30 seeds');
    });

    it('deleting a model makes every lineage view stale', async () => {
        const user = userEvent.setup();
        let deleted: string | undefined;
        mockApi();
        server.use(
            http.delete('/api/models/{model_id}', ({ params }) => {
                deleted = params.model_id;
                return new HttpResponse(null, { status: 200 }) as never;
            })
        );
        const queryClient = createQueryClient();
        const lineageKey = [
            'get',
            '/api/projects/{project_id}/models/lineage',
            { params: { path: { project_id: 'project-1' }, query: { scene_set: 'set-sim' } } },
        ] as const;
        queryClient.setQueryData(lineageKey, getMockedLineage('set-sim'));
        render(<ModelsPage />, {
            route: '/projects/project-1/models',
            path: '/projects/:project_id/models',
            queryClient,
        });

        const row = await screen.findByTestId(ID['real v2']);
        await user.click(within(row).getByRole('button', { name: 'More' }));
        await user.click(await screen.findByRole('menuitem', { name: 'Delete' }));
        await user.click(await screen.findByRole('button', { name: 'Delete' }));

        await waitFor(() => expect(deleted).toBe(ID['real v2']));
        await waitFor(() => expect(queryClient.getQueryState(lineageKey)?.isInvalidated).toBe(true));
    });
});
