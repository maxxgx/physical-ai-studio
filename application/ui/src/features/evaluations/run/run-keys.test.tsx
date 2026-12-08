import { describe, expect, it } from '@rstest/core';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { SchemaEvaluationTrial } from '../../../api/openapi-spec';
import {
    getMockedEvaluation,
    getMockedEvaluationTrial,
    getMockedLiveTrial,
    getMockedScene,
} from '../../../test-utils/mocks/mock-evaluation';
import { getMockedSessionEnvironment, getMockedSessionState } from '../../../test-utils/mocks/mock-observation';
import { renderRunPage } from '../../../test-utils/run-page-harness';

const MODELS = [
    { model_id: 'model-a', backend: 'openvino', device: 'auto', variant: 'original' as const, name: 'pi05 SPS (s26c)' },
];
const LABELS = [
    { id: 'l-w', name: 'Wrong box', color: 'gray' as const, key: 'w', builtin: null },
    { id: 'l-t', name: 'Timeout', color: 'gray' as const, key: null, builtin: 'timeout' as const },
];

const evaluationWith = (first: Partial<SchemaEvaluationTrial> = {}, live = false) =>
    getMockedEvaluation({
        models: MODELS,
        labels: LABELS,
        scenes: [getMockedScene({ id: 's1', name: 'Scene 1', photo: null, start: null })],
        trials: [
            getMockedEvaluationTrial({ index: 0, model_id: 'model-a', scene_id: 's1', ...first }),
            getMockedEvaluationTrial({ index: 1, model_id: 'model-a', scene_id: 's1' }),
        ],
        live: live ? getMockedLiveTrial({ index: 0, phase: 'running' }) : null,
    });

const state = getMockedSessionState({
    environment: getMockedSessionEnvironment({ cameras: [] }),
    model: { model_id: 'model-a', name: 'a', backend: 'openvino', device: 'auto', variant: 'original', tasks: [] },
});

const RUNNING = { status: 'running' as const, attempt: 1, started_at: new Date().toISOString() };
const SCORED = {
    status: 'scored' as const,
    result: 'success' as const,
    attempt: 1,
    editable: true,
    started_at: '2026-12-08T09:14:00Z',
    ended_at: '2026-12-08T09:14:29Z',
};

const space = () => userEvent.keyboard(' ');
const paths = (requests: { path: string }[]) => requests.map(({ path }) => path);

/** A ready trial on a simulated robot: its scene reset from the panel. */
const ready = async () => {
    await userEvent.click(await screen.findByRole('button', { name: /Reset/ }));
    await waitFor(async () => expect(await screen.findByRole('button', { name: /^Start trial/ })).toBeEnabled());
};

describe('Run keys', () => {
    it('lets an open dialog own the keyboard: Space on Cancel behind Finish now? closes it and starts nothing', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(), state, simulated: true });
        await ready();
        await userEvent.click(screen.getByRole('button', { name: 'More' }));
        await userEvent.click(await screen.findByRole('menuitem', { name: 'Finish early…' }));
        const cancel = within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Cancel' });
        cancel.focus();
        await space();

        await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument());
        expect(paths(view.requests).filter((path) => path.startsWith('start') || path === 'patch evaluation')).toEqual(
            []
        );
        expect(view.session.sent.some((command) => command.command === 'set_control')).toBe(false);
    });

    it('lets Space on Keep running close Stop and leave?, and stops nothing', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(RUNNING, true), state, simulated: true });
        await userEvent.click(await screen.findByRole('button', { name: 'Back' }));
        within(await screen.findByRole('alertdialog'))
            .getByRole('button', { name: 'Keep running' })
            .focus();
        await space();

        await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument());
        expect(paths(view.requests).filter((path) => path.startsWith('abort') || path.startsWith('start'))).toEqual([]);
    });

    it('only uncovers the cameras on the first Space while Results cover them; the next Space starts', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(), state, simulated: true });
        await ready();
        await userEvent.click(screen.getByRole('button', { name: 'Results' }));
        expect(await screen.findByRole('region', { name: 'Results so far' })).toBeInTheDocument();

        await space();
        await waitFor(() => expect(screen.queryByRole('region', { name: 'Results so far' })).not.toBeInTheDocument());
        expect(paths(view.requests).some((path) => path.startsWith('start'))).toBe(false);

        await space();
        await waitFor(() => expect(paths(view.requests)).toContain('start 0'));
    });

    it('scores with S and toggles a label with its key, ignoring Ctrl, ⌘ and Alt combinations and held keys', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(RUNNING, true), state, simulated: true });
        await screen.findByRole('button', { name: /Stop trial/ });

        fireEvent.keyDown(window, { key: 's', ctrlKey: true });
        fireEvent.keyDown(window, { key: 's', metaKey: true });
        fireEvent.keyDown(window, { key: 'f', altKey: true });
        fireEvent.keyDown(window, { key: 'w', repeat: true });
        await new Promise((resolve) => setTimeout(resolve, 100));
        expect(paths(view.requests).filter((path) => !path.startsWith('prepare'))).toEqual([]);

        fireEvent.keyDown(window, { key: 'w' });
        await waitFor(() => expect(paths(view.requests)).toContain('annotate 0'));
        fireEvent.keyDown(window, { key: 'S' });
        await waitFor(() => expect(paths(view.requests)).toContain('result 0'));
    });

    it('leaves letters typed in a note alone', async () => {
        const view = renderRunPage({ evaluation: evaluationWith(SCORED), state, simulated: true });
        await screen.findByTestId('saved-bar');
        fireEvent.keyDown(window, { key: 'n' });

        const note = await screen.findByRole('textbox', { name: 'Note' });
        await userEvent.type(note, 'fs r');
        expect(note).toHaveValue('fs r');
        expect(paths(view.requests).filter((path) => !path.startsWith('prepare'))).toEqual([]);
    });
});
