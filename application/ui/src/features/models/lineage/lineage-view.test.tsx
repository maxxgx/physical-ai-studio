import { rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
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
import { defaultEvaluationId, LineageView } from './lineage-view';

const chip = (name: string) =>
    within(screen.getByTestId(`lineage-node-${ID[name]}`)).getByTestId('score-chip').textContent;

const mockApi = () => {
    const asked: (string | null)[] = [];
    server.use(
        http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(LINEAGE_EVALUATIONS)),
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
        http.get('/api/projects/{project_id}/models/lineage', ({ request }) => {
            const evaluationId = new URL(request.url).searchParams.get('evaluation_id');
            asked.push(evaluationId);
            return HttpResponse.json(getMockedLineage(evaluationId));
        })
    );
    return asked;
};

const renderView = (onOpen = rs.fn()) =>
    render(<LineageView onOpen={onOpen} />, {
        route: '/projects/project-1/models',
        path: '/projects/:project_id/models',
    });

describe('defaultEvaluationId', () => {
    it('takes the latest evaluation that compares at least two models', () => {
        // The newest, Smoke test, has one model.
        expect(defaultEvaluationId(LINEAGE_EVALUATIONS)).toBe('evaluation-real-1113');
    });

    it('falls back to the latest, and to none without evaluations', () => {
        expect(defaultEvaluationId([LINEAGE_EVALUATIONS[2]])).toBe('evaluation-smoke');
        expect(defaultEvaluationId([])).toBeNull();
    });
});

describe('LineageView', () => {
    it('scores every model from the default evaluation, and "—" for the models not in it', async () => {
        const asked = mockApi();
        renderView();

        await screen.findByTestId(`lineage-node-${ID['r17 + dagger']}`);
        expect(asked).toEqual(['evaluation-real-1113']); // never a lineage without the picked evaluation first
        expect(chip('r17 + dagger')).toBe('8/10 · 80%');
        expect(chip('sim r17')).toBe('6/10 · 60%');
        expect(chip('pi05 base')).toBe('0/10 · 0%');
        expect(chip('sim r20')).toBe('—');
        expect(chip('ACT scratch')).toBe('—');
        expect(screen.getByTestId('lineage-caption')).toHaveTextContent('Real robot · Nov 13');
    });

    it('switches every score to the picked evaluation at once', async () => {
        const user = userEvent.setup();
        const asked = mockApi();
        renderView();
        await screen.findByTestId(`lineage-node-${ID['sim r20']}`);

        await user.click(screen.getByRole('button', { name: /Scores from/ }));
        await user.click(await screen.findByRole('option', { name: /Sim · 30 seeds/ }));

        await waitFor(() => expect(chip('sim r20')).toBe('26/30 · 87%'));
        expect(asked.at(-1)).toBe('evaluation-sim-30');
        expect(chip('r17 + dagger')).toBe('30/30 · 100%');
        // In Real robot · Nov 13 but not in this one: no number carried over from the other run.
        expect(chip('real demos')).toBe('—');
        expect(chip('r17 + real')).toBe('—');
        expect(screen.getByTestId('lineage-caption')).toHaveTextContent('Sim · 30 seeds');
    });

    it('shows a tree without scores when no evaluation is picked', async () => {
        const user = userEvent.setup();
        mockApi();
        renderView();
        await screen.findByTestId(`lineage-node-${ID['r17 + dagger']}`);

        await user.click(screen.getByRole('button', { name: /Scores from/ }));
        await user.click(await screen.findByRole('option', { name: 'No evaluation' }));

        await waitFor(() => expect(chip('r17 + dagger')).toBe('—'));
        expect(screen.getByTestId('lineage-caption')).toHaveTextContent('Pick an evaluation');
    });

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
        await screen.findByTestId(`lineage-node-${ID['ACT scratch']}`);
        expect(screen.getAllByText(/No parent recorded/)).toHaveLength(2);

        await user.click(screen.getByRole('button', { name: 'Set parent of ACT scratch' }));
        const dialog = await screen.findByRole('dialog');
        await user.click(within(dialog).getByRole('button', { name: /Parent model/ }));
        await user.click(await screen.findByRole('option', { name: /^pi05 base/ }));
        await user.click(within(dialog).getByRole('button', { name: 'Save' }));

        await waitFor(() => expect(body).toEqual({ model_id: ID['ACT scratch'], parent_model_id: ID['pi05 base'] }));
    });
});
