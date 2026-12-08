import { rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { Route, Routes, useLocation } from 'react-router';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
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

const mockApi = ({ fresh = false } = {}) => {
    const asked: (string | null)[] = [];
    server.use(
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
        http.get('/api/projects/{project_id}/models/lineage', ({ request }) => {
            const set = new URL(request.url).searchParams.get('scene_set');
            asked.push(set);
            const lineage = getMockedLineage(set);
            return HttpResponse.json(
                fresh
                    ? {
                          ...lineage,
                          scene_sets: [],
                          selected_scene_set: null,
                          nodes: lineage.nodes.map((node) => ({ ...node, score: null })),
                      }
                    : lineage
            );
        }),
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(fresh ? [] : LINEAGE_EVALUATIONS)),
        http.get('/api/jobs', () => HttpResponse.json([])),
        http.get('/api/models/{model_id}', ({ params }) =>
            HttpResponse.json(
                getMockedModelDetailResponse({ model: LINEAGE_MODELS.find((model) => model.id === params.model_id) })
            )
        )
    );
    return asked;
};

/** Where Evaluate went, as the setup page reads it. */
const SetupProbe = () => <div data-testid='setup'>{useLocation().search}</div>;

const renderPage = (search = '') =>
    render(
        <Routes>
            <Route path='models' element={<ModelsPage />} />
            <Route path='evaluations/new' element={<SetupProbe />} />
        </Routes>,
        { route: `/projects/project-1/models${search}`, path: '/projects/:project_id/*' }
    );

const select = async (user: ReturnType<typeof userEvent.setup>, name: string) =>
    user.click(await screen.findByRole('checkbox', { name: `Select ${name}` }));

describe('ModelsPage - List', () => {
    beforeEach(() => {
        rs.stubGlobal('WebSocket', FakeWebSocket);
    });
    afterEach(() => {
        rs.unstubAllGlobals();
    });

    it('counts the selection on one Evaluate button, in pick order, and refuses a fifth model', async () => {
        const user = userEvent.setup();
        mockApi();
        renderPage();

        expect(await screen.findByRole('button', { name: 'Evaluate…' })).toBeEnabled();
        await select(user, 'sim r20');
        expect(screen.getByRole('button', { name: 'Evaluate 1 model' })).toBeEnabled();
        for (const name of ['sim r17', 'real demos', 'r17 + dagger']) {
            await select(user, name);
        }
        expect(screen.getAllByRole('button', { name: /^Evaluate/ })).toHaveLength(1);
        expect(screen.getByRole('button', { name: 'Evaluate 4 models' })).toBeEnabled();

        await select(user, 'r17 + real');
        expect(screen.getByRole('button', { name: 'Evaluate 5 models' })).toBeDisabled();
        expect(screen.getByRole('button', { name: 'Evaluate 5 models: up to 4 models' })).toBeInTheDocument();

        await select(user, 'r17 + real');
        await user.click(screen.getByRole('button', { name: 'Evaluate 4 models' }));
        const search = new URLSearchParams((await screen.findByTestId('setup')).textContent ?? '');
        expect(search.getAll('models')).toEqual([ID['sim r20'], ID['sim r17'], ID['real demos'], ID['r17 + dagger']]);
    }, 20_000);

    it('selects only the rows a search shows', async () => {
        const user = userEvent.setup();
        mockApi();
        renderPage();

        await select(user, 'ACT scratch');
        await user.type(screen.getByRole('searchbox', { name: 'Search models' }), 'r17');
        await waitFor(() =>
            expect(screen.queryByRole('checkbox', { name: 'Select real demos' })).not.toBeInTheDocument()
        );
        await user.click(screen.getByRole('checkbox', { name: 'Select all shown' }));

        // sim r17, r17 + dagger and r17 + real; ACT scratch stays selected, hidden rows are not added.
        expect(await screen.findByRole('button', { name: 'Evaluate 4 models' })).toBeInTheDocument();
        await user.clear(screen.getByRole('searchbox', { name: 'Search models' }));
        expect(await screen.findByRole('checkbox', { name: 'Select real demos' })).not.toBeChecked();
        expect(screen.getByRole('checkbox', { name: 'Select sim r20' })).not.toBeChecked();
        expect(screen.getByRole('checkbox', { name: 'Select r17 + real' })).toBeChecked();
        expect(screen.getByRole('checkbox', { name: 'Select ACT scratch' })).toBeChecked();
    }, 20_000);

    it('offers Fine-tune…, Download and Delete in the row menu', async () => {
        const user = userEvent.setup();
        mockApi();
        renderPage();

        const row = await screen.findByTestId(ID['sim r17']);
        await user.click(within(row).getByRole('button', { name: 'More' }));
        expect(screen.getAllByRole('menuitem').map((item) => item.textContent)).toEqual([
            'Fine-tune…',
            'Download',
            'Delete',
        ]);
    });

    it('scores every model from the scene set in ?set=, best first', async () => {
        const asked = mockApi();
        renderPage('?set=set-sim');

        await waitFor(() => expect(screen.getByTestId(ID['r17 + dagger'])).toHaveTextContent('30/30'));
        expect(asked).toEqual(['set-sim']);
        expect(screen.getByTestId(ID['sim r20'])).toHaveTextContent('26/30');
        expect(within(screen.getByTestId(ID['real demos'])).getByTestId('score-cell')).toHaveTextContent('—');
        const order = screen
            .getAllByRole('checkbox', { name: /^Select (?!all)/ })
            .map((box) => box.getAttribute('aria-label'));
        expect(order.slice(0, 3)).toEqual(['Select r17 + dagger', 'Select sim r20', 'Select sim r17']);
        expect(screen.getByTestId(ID['sim r17'])).toHaveTextContent('from pi05 base');
    });

    it('says a fresh project has no evaluations to score from', async () => {
        mockApi({ fresh: true });
        renderPage();

        const picker = await screen.findByRole('button', { name: /Scores/ });
        await waitFor(() => expect(picker).toHaveTextContent('No evaluations yet'));
        expect(screen.getAllByTestId('score-cell').every((cell) => cell.textContent === '—')).toBe(true);
    });
});
