import { rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { createQueryClient } from '../../../query-client/query-client';
import { getMockedLineage, LINEAGE_MODEL_IDS as ID, LINEAGE_MODELS } from '../../../test-utils/mocks/mock-lineage';
import { render } from '../../../test-utils/render';
import { SetParentDialog } from './set-parent-dialog';

const byName = (name: string) => {
    const model = LINEAGE_MODELS.find((candidate) => candidate.id === ID[name]);
    if (!model) {
        throw new Error(`no mocked model ${name}`);
    }
    return model;
};

const options = () =>
    within(screen.getByRole('dialog'))
        .queryAllByRole('option')
        .map((option) => option.textContent ?? '');

describe('SetParentDialog', () => {
    it('leaves the model, its descendants and models of another policy out of the choices', async () => {
        render(<SetParentDialog model={byName('sim r17')} models={LINEAGE_MODELS} close={rs.fn()} />);

        const names = options().map((option) => option.split(' · ')[0].replace(/ v\d+$/, ''));
        expect(names).not.toContain('sim r17');
        expect(names).not.toContain('r17 + dagger');
        expect(names).not.toContain('r17 + real');
        expect(names).not.toContain('ACT scratch'); // an ACT model is no parent for a pi05 one
        expect(names.toSorted()).toEqual(['pi05 base', 'real 11-20 hf', 'real demos', 'real v2', 'sim r20']);
    });

    it('says so when no model of its policy can be the parent, and filters by what is typed', async () => {
        const user = userEvent.setup();
        const { unmount } = render(
            <SetParentDialog model={byName('ACT scratch')} models={LINEAGE_MODELS} close={rs.fn()} />
        );
        expect(options()).toEqual([]);
        expect(screen.getByText(/No other ACT model of this project can be its parent/)).toBeInTheDocument();
        unmount();

        render(<SetParentDialog model={byName('real 11-20 hf')} models={LINEAGE_MODELS} close={rs.fn()} />);
        await user.type(screen.getByRole('searchbox', { name: 'Parent model' }), 'r17');
        expect(options().map((option) => option.split(' · ')[0])).toEqual([
            'r17 + real v3',
            'r17 + dagger v3',
            'sim r17 v2',
        ]);
    });

    it('replaces the parent, refreshes every lineage of the project and closes', async () => {
        const user = userEvent.setup();
        const close = rs.fn();
        let body: unknown;
        server.use(
            http.put('/api/models/{model_id}/parent', async ({ request }) => {
                body = await request.json();
                return HttpResponse.json(byName('real v2'));
            })
        );
        const queryClient = createQueryClient();
        const lineageKey = [
            'get',
            '/api/projects/{project_id}/models/lineage',
            { params: { path: { project_id: 'project-1' }, query: { evaluation_id: 'evaluation-real-1113' } } },
        ] as const;
        queryClient.setQueryData(lineageKey, getMockedLineage('evaluation-real-1113'));
        render(<SetParentDialog model={byName('real v2')} models={LINEAGE_MODELS} close={close} />, { queryClient });
        expect(screen.getByText(/Fine-tuned from real demos/)).toBeInTheDocument();

        await user.click(screen.getByRole('option', { name: /^sim r20/ }));
        await user.click(screen.getByRole('button', { name: 'Save' }));

        await waitFor(() => expect(close).toHaveBeenCalledOnce());
        expect(body).toEqual({ parent_model_id: ID['sim r20'] });
        expect(queryClient.getQueryState(lineageKey)?.isInvalidated).toBe(true);
    });

    it('clears the parent', async () => {
        const user = userEvent.setup();
        let body: unknown;
        server.use(
            http.put('/api/models/{model_id}/parent', async ({ request }) => {
                body = await request.json();
                return HttpResponse.json(byName('real v2'));
            })
        );
        render(<SetParentDialog model={byName('real v2')} models={LINEAGE_MODELS} close={rs.fn()} />);

        await user.click(screen.getByRole('button', { name: 'Clear parent' }));
        await waitFor(() => expect(body).toEqual({ parent_model_id: null }));
    });

    it('shows why the server refused a parent and stays open', async () => {
        const user = userEvent.setup();
        const close = rs.fn();
        server.use(
            http.put('/api/models/{model_id}/parent', () =>
                HttpResponse.json(
                    {
                        message:
                            "'real v2' descends from 'pi05 base', so it cannot be its parent: that would make a cycle.",
                        error_code: 'invalid_model_parent',
                    } as never,
                    { status: 400 }
                )
            )
        );
        // The list it was opened with is out of date: real v2 is now below pi05 base.
        const stale = LINEAGE_MODELS.map((model) =>
            model.id === ID['real v2'] ? { ...model, parent_model_id: null } : model
        );
        render(<SetParentDialog model={byName('pi05 base')} models={stale} close={close} />);
        expect(screen.queryByRole('button', { name: 'Clear parent' })).not.toBeInTheDocument();
        expect(screen.getByText(/No parent recorded/)).toBeInTheDocument();

        await user.click(screen.getByRole('option', { name: /^real v2/ }));
        await user.click(screen.getByRole('button', { name: 'Save' }));

        expect(await screen.findByText(/that would make a cycle/)).toBeInTheDocument();
        expect(close).not.toHaveBeenCalled();
    });
});
