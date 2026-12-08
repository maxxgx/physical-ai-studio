import { describe, expect, it, rs } from '@rstest/core';
import { screen, within } from '@testing-library/react';
import { HttpResponse } from 'msw';
import { Route, Routes } from 'react-router';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { getMainPageInProjectUrl } from '../../routes/projects/project-navigation';
import { apiError } from '../../test-utils/mocks/mock-api-error';
import { getMockedEvaluation } from '../../test-utils/mocks/mock-evaluation';
import { render } from '../../test-utils/render';
import { EvaluationsIndex, EvaluationsLayout } from './list/evaluations-layout';
import { ResultsPage } from './results/results-page';
import { RunPage } from './run/run-page';
import { SetupPage } from './setup/setup-page';
import { newEvaluationUrl, readModelIds } from './urls';
import { WorkspaceRobotProvider } from './workspace/evaluate-workspace';

rs.mock('../runtime-session/runtime-session-provider', () => ({
    useRuntimeSession: () => ({ state: null, statuses: {}, send: async () => ({ ok: true }) }),
    useOptionalRuntimeSession: () => null,
}));

const PROJECT = 'project-1';
const OTHER = getMockedEvaluation({ id: 'evaluation-other', name: 'Other run' });

const notFound = () => apiError(404, 'not_found', 'Evaluation not found');

const evaluationRoutes = (
    <Routes>
        <Route path='evaluations' element={<EvaluationsLayout />}>
            <Route index element={<EvaluationsIndex />} />
            <Route path=':evaluation_id' element={<ResultsPage />} />
        </Route>
    </Routes>
);

describe('Evaluations routes', () => {
    it('keeps the Evaluations tab on every evaluation route', () => {
        for (const path of [
            '/projects/p-1/evaluations',
            '/projects/p-1/evaluations/new',
            '/projects/p-1/evaluations/e-1',
            '/projects/p-1/evaluations/e-1/run',
            '/projects/p-1/evaluations/scene-sets/set-1',
        ]) {
            expect(getMainPageInProjectUrl(path)).toBe('evaluations');
        }
    });

    it('carries model ids with plus signs, commas and spaces through the setup address', async () => {
        const ids = ['pi05 r15+r25 (8k)', 'a,b', 'plain'];
        const url = newEvaluationUrl(PROJECT, { modelIds: ids });
        const search = new URLSearchParams(url.split('?')[1]);
        expect(readModelIds(search)).toEqual(ids);

        render(<SetupPage />, { route: url, path: '/projects/:project_id/evaluations/new' });

        const list = await screen.findByRole('list', { name: 'Models' });
        expect(
            within(list)
                .getAllByRole('listitem')
                .map((item) => item.textContent)
        ).toEqual(ids);
    });

    it('says an unknown evaluation is not found, and never shows another run in its place', async () => {
        server.use(
            http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json([OTHER])),
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', notFound)
        );

        render(evaluationRoutes, {
            route: `/projects/${PROJECT}/evaluations/missing`,
            path: '/projects/:project_id/*',
        });

        expect(await screen.findByRole('heading', { name: 'Evaluation not found' })).toBeInTheDocument();
        expect(screen.queryByText('Evaluation complete.')).not.toBeInTheDocument();
        expect(screen.getByRole('link', { name: /Other run/ })).not.toHaveAttribute('aria-current');
    });

    it('says an unknown evaluation is not found on the run page too', async () => {
        server.use(http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', notFound));

        render(
            <WorkspaceRobotProvider>
                <RunPage />
            </WorkspaceRobotProvider>,
            {
                route: `/projects/${PROJECT}/evaluations/missing/run`,
                path: '/projects/:project_id/evaluations/:evaluation_id/run',
            }
        );

        expect(await screen.findByRole('heading', { name: 'Evaluation not found' })).toBeInTheDocument();
    });

    it('starts a new evaluation in the same project', async () => {
        server.use(http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json([])));

        render(evaluationRoutes, { route: `/projects/${PROJECT}/evaluations`, path: '/projects/:project_id/*' });

        expect(await screen.findByRole('heading', { name: 'No evaluations yet' })).toBeInTheDocument();
        for (const link of screen.getAllByRole('button', { name: 'New evaluation' })) {
            expect(link).toHaveAttribute('href', `/projects/${PROJECT}/evaluations/new`);
        }
    });

    it('opens the newest evaluation from the tab', async () => {
        const older = getMockedEvaluation({ id: 'e-old', name: 'Older', started_at: '2026-12-04T10:43:00Z' });
        const newer = getMockedEvaluation({ id: 'e-new', name: 'Newer', started_at: '2026-12-07T21:00:00Z' });
        server.use(
            http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json([older, newer])),
            http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', ({ params }) =>
                HttpResponse.json(params.evaluation_id === 'e-new' ? newer : older)
            )
        );

        render(evaluationRoutes, { route: `/projects/${PROJECT}/evaluations`, path: '/projects/:project_id/*' });

        const card = await screen.findByRole('link', { name: /Newer/ });
        expect(await within(card.parentElement ?? card).findByRole('link', { name: /Newer/ })).toHaveAttribute(
            'aria-current',
            'page'
        );
    });
});
