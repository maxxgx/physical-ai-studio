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
            HttpResponse.json(getMockedLineage(new URL(request.url).searchParams.get('evaluation_id')))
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

    it('opens on the Lineage tab from a link, and a clicked node opens its row in the Models tab', async () => {
        const user = userEvent.setup();
        mockApi();
        renderPage('?view=lineage');

        expect(await screen.findByRole('tab', { name: 'Lineage', selected: true })).toBeInTheDocument();
        await user.click(await screen.findByTestId(`lineage-node-${ID['real v2']}`));

        expect(await screen.findByRole('tab', { name: 'Models', selected: true })).toBeInTheDocument();
        // The row of the clicked model is open: its parent line shows.
        expect(await screen.findByText('Fine-tuned from real demos v2')).toBeInTheDocument();
    });

    it('sets a parent from the row menu', async () => {
        const user = userEvent.setup();
        let body: unknown;
        mockApi();
        server.use(
            http.put('/api/models/{model_id}/parent', async ({ request, params }) => {
                body = { model_id: params.model_id, ...((await request.json()) as object) };
                return HttpResponse.json(LINEAGE_MODELS[7]);
            })
        );
        renderPage();

        const row = await screen.findByTestId(ID['real 11-20 hf']);
        await user.click(within(row).getByRole('button', { name: 'options' }));
        await user.click(await screen.findByRole('menuitem', { name: 'Set parent…' }));
        await user.click(await screen.findByRole('option', { name: /^r17 \+ dagger/ }));
        await user.click(screen.getByRole('button', { name: 'Save' }));

        await waitFor(() =>
            expect(body).toEqual({ model_id: ID['real 11-20 hf'], parent_model_id: ID['r17 + dagger'] })
        );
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
            { params: { path: { project_id: 'project-1' }, query: { evaluation_id: 'evaluation-sim-30' } } },
        ] as const;
        queryClient.setQueryData(lineageKey, getMockedLineage('evaluation-sim-30'));
        render(<ModelsPage />, {
            route: '/projects/project-1/models',
            path: '/projects/:project_id/models',
            queryClient,
        });

        const row = await screen.findByTestId(ID['real v2']);
        await user.click(within(row).getByRole('button', { name: 'options' }));
        await user.click(await screen.findByRole('menuitem', { name: 'Delete' }));

        await waitFor(() => expect(deleted).toBe(ID['real v2']));
        await waitFor(() => expect(queryClient.getQueryState(lineageKey)?.isInvalidated).toBe(true));
    });
});
