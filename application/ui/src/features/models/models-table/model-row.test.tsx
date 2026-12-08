import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaModel, SchemaTrainJob } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedDataset } from '../../../test-utils/mocks/mock-dataset';
import { getMockedEnvironment } from '../../../test-utils/mocks/mock-environment';
import { render } from '../../../test-utils/render';
import { ModelRow } from './model-row';

/**
 * jsdom does not implement `EventSource`, and MSW does not intercept it (no
 * EventSource interceptor exists in `@mswjs/interceptors`). `MetricsContent`
 * calls the real browser `EventSource` via `fetchSSE`, so it must be stubbed
 * here or the panel would throw `ReferenceError: EventSource is not defined`.
 * The stub resolves the stream immediately so the async iterator in
 * `fetchSSE` terminates without hanging the test.
 */
class ImmediatelyClosingEventSource extends EventTarget {
    onmessage: ((event: { data: string }) => void) | null = null;
    onerror: (() => void) | null = null;

    constructor() {
        super();
        queueMicrotask(() => this.onmessage?.({ data: 'DONE' }));
    }

    close() {}
}

const model: SchemaModel = {
    id: 'model-1',
    name: 'pick-and-place',
    path: '/models/pick-and-place',
    policy: 'act',
    properties: {},
    project_id: 'project-1',
    dataset_id: null,
    snapshot_id: null,
    train_job_id: 'job-1',
    parent_model_id: null,
    version: 1,
    created_at: '2026-07-14T12:00:00Z',
    available_backends: [],
    lora_enabled: false,
    lora_use_dora: false,
    snapflow_enabled: false,
};

const modelDetailResponse = {
    model,
    exports: [],
    training_summary: null,
    hparams: null,
};

const dataset = getMockedDataset();

const environment = getMockedEnvironment();

const renderModelRow = ({
    modelOverride,
    trainingJobOverride,
    onDelete = rs.fn(),
    onRetrain = rs.fn(),
}: {
    modelOverride?: Partial<SchemaModel>;
    trainingJobOverride?: SchemaTrainJob;
    onDelete?: () => void;
    onRetrain?: () => void;
} = {}) => {
    return render(
        <ModelRow
            model={{ ...model, ...modelOverride }}
            trainingJob={trainingJobOverride}
            onDelete={onDelete}
            onRetrain={onRetrain}
        />
    );
};

describe('ModelRow', () => {
    beforeAll(() => {
        rs.stubGlobal('EventSource', ImmediatelyClosingEventSource);
    });

    afterAll(() => {
        rs.unstubAllGlobals();
    });

    beforeEach(() => {
        server.use(
            http.get('/api/models/{model_id}', () => HttpResponse.json(modelDetailResponse)),
            http.get('/api/policies/backends', () => HttpResponse.json({})),
            http.get('/api/dataset/{dataset_id}', () => HttpResponse.json(dataset)),
            http.get('/api/projects/{project_id}/environments/{environment_id}', () => HttpResponse.json(environment))
        );
    });

    it('renders the name, the policy and when it was added', () => {
        renderModelRow({ modelOverride: { version: 2, lora_enabled: true } });

        expect(screen.getByText('pick-and-place')).toBeInTheDocument();
        expect(screen.getByText('v2')).toBeInTheDocument();
        expect(screen.getByText('ACT')).toBeInTheDocument();
        expect(screen.getByText('Trained 14 Jul')).toBeInTheDocument();
    });

    it('offers Fine-tune…, Download and Delete in the row menu, and asks before deleting', async () => {
        const user = userEvent.setup();
        const onDelete = rs.fn();
        renderModelRow({ onDelete });

        await user.click(screen.getByRole('button', { name: 'More' }));

        expect(screen.getAllByRole('menuitem').map((item) => item.textContent)).toEqual([
            'Fine-tune…',
            'Download',
            'Delete',
        ]);
        await user.click(screen.getByRole('menuitem', { name: 'Delete' }));
        expect(onDelete).not.toHaveBeenCalled();
        await user.click(await screen.findByRole('button', { name: 'Delete' }));
        expect(onDelete).toHaveBeenCalledTimes(1);
    });

    it('does not render the detail panel initially', () => {
        renderModelRow();

        expect(screen.queryByRole('tab', { name: 'Formats' })).not.toBeInTheDocument();
    });

    it('reveals the panel tabs when the row is clicked', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.click(screen.getByText('pick-and-place'));

        expect(await screen.findByRole('tab', { name: 'Formats' })).toBeInTheDocument();
        expect(screen.getByRole('tab', { name: 'Metrics' })).toBeInTheDocument();
        // TODO: Remove the comment once training datasets are supported
        /*expect(screen.getByRole('tab', { name: 'Training Datasets' })).toBeInTheDocument();*/
        expect(screen.getByRole('tab', { name: 'Training details' })).toBeInTheDocument();
    });

    it('does not collapse the row when a tab inside the panel is clicked', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.click(screen.getByText('pick-and-place'));
        expect(await screen.findByRole('tab', { name: 'Formats' })).toBeInTheDocument();

        await user.click(screen.getByRole('tab', { name: 'Metrics' }));

        expect(screen.getByRole('tab', { name: 'Formats' })).toBeInTheDocument();
    });

    it('collapses an expanded row when it is clicked again', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.click(screen.getByText('pick-and-place'));
        expect(await screen.findByRole('tab', { name: 'Formats' })).toBeInTheDocument();

        await user.click(screen.getAllByText('pick-and-place')[0]);

        expect(screen.queryByRole('tab', { name: 'Formats' })).not.toBeInTheDocument();
    });

    it('renders the Run model button', () => {
        renderModelRow();

        expect(screen.getByRole('button', { name: 'Run model' })).toBeInTheDocument();
    });

    it('keeps missing-policy models visible and lets the training wizard check retraining availability', async () => {
        const user = userEvent.setup();
        renderModelRow({
            modelOverride: {
                policy: 'removed_policy',
            },
        });
        expect(screen.getByText('REMOVED_POLICY')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Run model' })).toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'More' }));
        expect(screen.getByRole('menuitem', { name: 'Fine-tune…' })).not.toHaveAttribute('aria-disabled', 'true');
        expect(screen.getByRole('menuitem', { name: 'Download' })).not.toHaveAttribute('aria-disabled', 'true');
    });

    it('two rows can be expanded simultaneously', async () => {
        const user = userEvent.setup();
        const secondModel: SchemaModel = { ...model, id: 'model-2', name: 'stack-blocks' };

        render(
            <>
                <ModelRow model={model} trainingJob={undefined} onDelete={rs.fn()} onRetrain={rs.fn()} />
                <ModelRow model={secondModel} trainingJob={undefined} onDelete={rs.fn()} onRetrain={rs.fn()} />
            </>
        );

        await user.click(screen.getByText('pick-and-place'));
        await user.click(screen.getByText('stack-blocks'));

        expect(await screen.findAllByRole('tab', { name: 'Formats' })).toHaveLength(2);
    });

    it('names the disclosure button "Show details for {model.name}" and exposes aria-expanded', async () => {
        const user = userEvent.setup();
        renderModelRow();

        const disclosureButton = screen.getByRole('button', { name: 'Show details for pick-and-place' });
        expect(disclosureButton).toHaveAttribute('aria-expanded', 'false');

        await user.click(disclosureButton);

        expect(await screen.findByRole('tab', { name: 'Formats' })).toBeInTheDocument();
        expect(disclosureButton).toHaveAttribute('aria-expanded', 'true');
    });

    it('is expandable via the keyboard', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.tab();
        expect(screen.getByRole('button', { name: 'Show details for pick-and-place' })).toHaveFocus();

        await user.keyboard('{Enter}');

        expect(await screen.findByRole('tab', { name: 'Formats' })).toBeInTheDocument();
    });
});
