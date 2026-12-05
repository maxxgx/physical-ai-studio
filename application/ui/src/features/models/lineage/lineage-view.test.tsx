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

const renderView = (onOpen = rs.fn(), queryClient = createQueryClient()) =>
    render(<LineageView onOpen={onOpen} />, {
        route: '/projects/project-1/models',
        path: '/projects/:project_id/models',
        queryClient,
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

    it("says a linked dataset has no episodes in the bar's place, and which dataset it is, apart from an unknown mix", async () => {
        server.use(
            http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(LINEAGE_EVALUATIONS)),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
            http.get('/api/projects/{project_id}/models/lineage', ({ request }) =>
                HttpResponse.json(getMockedImportLineage(new URL(request.url).searchParams.get('evaluation_id')))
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
                HttpResponse.json(getMockedImportLineage(new URL(request.url).searchParams.get('evaluation_id')))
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
                    : HttpResponse.json(getMockedLineage(new URL(request.url).searchParams.get('evaluation_id')))
            )
        );
        renderView();

        expect(await screen.findByText(/The lineage could not be loaded: database is locked/)).toBeInTheDocument();
        fail = false;
        await user.click(screen.getByRole('button', { name: 'Retry' }));
        expect(await screen.findByTestId(`lineage-node-${ID['sim r17']}`)).toBeInTheDocument();
        expect(screen.queryByTestId('lineage-error')).not.toBeInTheDocument();
    });

    it('falls back to the default evaluation when the picked one is deleted', async () => {
        const user = userEvent.setup();
        let evaluations = LINEAGE_EVALUATIONS;
        const asked = mockApi();
        server.use(http.get('/api/projects/{project_id}/evaluations', () => HttpResponse.json(evaluations)));
        const queryClient = createQueryClient();
        renderView(rs.fn(), queryClient);
        await screen.findByTestId(`lineage-node-${ID['sim r20']}`);
        await user.click(screen.getByRole('button', { name: /Scores from/ }));
        await user.click(await screen.findByRole('option', { name: /Sim · 30 seeds/ }));
        await waitFor(() => expect(chip('sim r20')).toBe('26/30 · 87%'));

        evaluations = LINEAGE_EVALUATIONS.filter((evaluation) => evaluation.id !== 'evaluation-sim-30');
        await queryClient.invalidateQueries({ queryKey: ['get', '/api/projects/{project_id}/evaluations'] });

        await waitFor(() => expect(chip('r17 + dagger')).toBe('8/10 · 80%'));
        expect(chip('sim r20')).toBe('—');
        expect(asked.at(-1)).toBe('evaluation-real-1113');
        expect(screen.getByTestId('lineage-caption')).toHaveTextContent('Real robot · Nov 13');
    });

    it('reads the list again and falls back when the server no longer has the cached evaluation', async () => {
        // The list in the cache is fresh by its 5-minute window, but Real robot · Nov 13 was deleted since.
        const remaining = LINEAGE_EVALUATIONS.filter((evaluation) => evaluation.id !== 'evaluation-real-1113');
        const asked: (string | null)[] = [];
        let listReads = 0;
        server.use(
            http.get('/api/projects/{project_id}/evaluations', () => {
                listReads += 1;
                return HttpResponse.json(remaining);
            }),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
            http.get('/api/projects/{project_id}/models/lineage', ({ request }) => {
                const evaluationId = new URL(request.url).searchParams.get('evaluation_id');
                asked.push(evaluationId);
                if (evaluationId === 'evaluation-real-1113') {
                    return HttpResponse.json(
                        {
                            error_code: 'Evaluation_not_found',
                            message: 'The requested Evaluation could not be found.',
                            http_status: 404,
                        } as never,
                        { status: 404 }
                    );
                }
                return HttpResponse.json(getMockedLineage(evaluationId));
            })
        );
        const queryClient = createQueryClient();
        queryClient.setQueryData(
            ['get', '/api/projects/{project_id}/evaluations', { params: { path: { project_id: 'project-1' } } }],
            LINEAGE_EVALUATIONS
        );
        renderView(rs.fn(), queryClient);

        // Falls back to the newest remaining one with two models or more: Sim · 30 seeds.
        await waitFor(() => expect(chip('sim r20')).toBe('26/30 · 87%'));
        expect(asked).toEqual(['evaluation-real-1113', 'evaluation-sim-30']);
        expect(listReads).toBe(1); // read once, because of the 404
        expect(screen.queryByTestId('lineage-error')).not.toBeInTheDocument();
        expect(screen.getByTestId('lineage-caption')).toHaveTextContent('Sim · 30 seeds');
    });

    it('keeps an explicit pick pending until the fresh list confirms it is gone, then falls back once', async () => {
        const user = userEvent.setup();
        // The cached list's default is Real robot · Nov 13; the fresh list has a newer two-model evaluation, which is
        // its default, and no longer has Smoke test, the non-default pick.
        const newer = {
            ...LINEAGE_EVALUATIONS[0],
            id: 'evaluation-newer',
            name: 'Sim · rerun',
            created_at: '2026-11-15T08:00:00Z',
        };
        const fresh = [...LINEAGE_EVALUATIONS.filter((evaluation) => evaluation.id !== 'evaluation-smoke'), newer];
        let listed = LINEAGE_EVALUATIONS;
        let releaseList: () => void = () => {};
        const asked: (string | null)[] = [];
        server.use(
            http.get('/api/projects/{project_id}/evaluations', async () => {
                if (listed === fresh) {
                    await new Promise<void>((resolve) => (releaseList = resolve));
                }
                return HttpResponse.json(listed);
            }),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json(LINEAGE_MODELS)),
            http.get('/api/projects/{project_id}/models/lineage', ({ request }) => {
                const evaluationId = new URL(request.url).searchParams.get('evaluation_id');
                asked.push(evaluationId);
                if (evaluationId === 'evaluation-smoke' && listed === fresh) {
                    return HttpResponse.json(
                        { error_code: 'Evaluation_not_found', message: 'Gone', http_status: 404 } as never,
                        { status: 404 }
                    );
                }
                if (evaluationId === 'evaluation-newer') {
                    const lineage = getMockedLineage('evaluation-sim-30');
                    return HttpResponse.json({
                        ...lineage,
                        evaluation: lineage.evaluation && {
                            ...lineage.evaluation,
                            id: 'evaluation-newer',
                            name: 'Sim · rerun',
                        },
                    });
                }
                return HttpResponse.json(getMockedLineage(evaluationId));
            })
        );
        const queryClient = createQueryClient();
        renderView(rs.fn(), queryClient);
        await waitFor(() => expect(chip('r17 + dagger')).toBe('8/10 · 80%')); // Real robot · Nov 13, the default

        listed = fresh; // Smoke test is deleted on the server; the cached list still has it
        await user.click(screen.getByRole('button', { name: /Scores from/ }));
        await user.click(await screen.findByRole('option', { name: /Smoke test/ }));

        // The 404 for Smoke test: the list is being read again; nothing is drawn meanwhile, least of all the stale
        // default's scores.
        await waitFor(() => expect(asked).toContain('evaluation-smoke'));
        await waitFor(() => expect(screen.queryByTestId('lineage-tree')).not.toBeInTheDocument());
        await new Promise((resolve) => setTimeout(resolve, 50));
        expect(screen.queryByTestId('lineage-tree')).not.toBeInTheDocument();
        releaseList();

        await waitFor(() => expect(screen.getByTestId('lineage-caption')).toHaveTextContent('Sim · rerun'));
        expect(chip('sim r20')).toBe('26/30 · 87%');
        // Straight from the pick to the fresh default: the stale default was never asked for again.
        expect(asked.slice(asked.indexOf('evaluation-smoke'))).toEqual(['evaluation-smoke', 'evaluation-newer']);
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
