import { describe, expect, it } from '@rstest/core';
import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { Route, Routes } from 'react-router';

import { SchemaDatasetOutput } from '../../api/openapi-spec';
import { http } from '../../api/utils';
import { DatasetPicker } from '../../features/models/train-model-dialog/setup-step';
import { server } from '../../msw-node-setup';
import { getMockedDataset } from '../../test-utils/mocks/mock-dataset';
import { getMockedEpisode } from '../../test-utils/mocks/mock-episode';
import { getMockedEpisodeDetail } from '../../test-utils/mocks/mock-episode-detail';
import { getMockedProject } from '../../test-utils/mocks/mock-project';
import { getMockedRecording } from '../../test-utils/mocks/mock-recordings';
import { render } from '../../test-utils/render';
import { Index as Datasets } from './index';
import { EvaluationRecordingPage, EvaluationRecordingsPage } from './recordings';

const PROJECT = 'project-1';

const RECORDINGS = [
    getMockedRecording({ episodes: 3 }, { evaluation_id: 'e-2240', evaluation_started_at: '2026-12-07T22:40:00' }),
    getMockedRecording({ episodes: 6 }, { evaluation_id: 'e-2100', evaluation_started_at: '2026-12-07T21:00:00' }),
    getMockedRecording(
        { episodes: 5 },
        { evaluation_id: 'e-deleted', evaluation_started_at: '2026-12-05T23:10:00', evaluation_deleted: true }
    ),
    getMockedRecording(
        {
            episodes: 0,
            dataset: getMockedDataset({
                id: 'dataset-orphan',
                name: 'Eval · Desk twin · held-out seeds · 2026-12-04 10.20',
                kind: 'evaluation',
                read_only: true,
            }),
        },
        null
    ),
];

const MODEL_LINK = getMockedDataset({ id: 'dataset-link', name: 'bucket sort sim (model link)', kind: 'model_link' });

const mockApi = (datasets: SchemaDatasetOutput[]) =>
    server.use(
        http.get('/api/projects/{project_id}', () =>
            HttpResponse.json(getMockedProject({ id: PROJECT, datasets }) as never)
        ),
        http.get('/api/projects/{project_id}/evaluation-recordings', () => HttpResponse.json(RECORDINGS))
    );

describe('Evaluation recordings', () => {
    it('keeps recordings and model links out of the tabs: an empty Datasets page links to the recordings', async () => {
        mockApi([...RECORDINGS.map(({ dataset }) => dataset), MODEL_LINK]);

        render(<Datasets />, { route: `/projects/${PROJECT}/datasets`, path: '/projects/:project_id/datasets' });

        expect(await screen.findByRole('heading', { name: 'No datasets yet' })).toBeInTheDocument();
        expect(await screen.findByRole('button', { name: /Evaluation recordings · 4/ })).toBeInTheDocument();
        expect(screen.queryByRole('tablist')).not.toBeInTheDocument();
        expect(screen.queryByText('bucket sort sim (model link)')).not.toBeInTheDocument();
    });

    it('lists one row per recording, with the evaluation linked and the unlinked one never deletable', async () => {
        mockApi([]);

        render(<EvaluationRecordingsPage />, {
            route: `/projects/${PROJECT}/datasets/recordings`,
            path: '/projects/:project_id/datasets/recordings',
        });

        const list = await screen.findByRole('list', { name: 'Evaluation recordings' });
        const rows = within(list).getAllByRole('listitem');
        expect(rows.map((row) => row.getAttribute('aria-label'))).toEqual([
            '7 Dec, 22:40 · Desk twin · held-out seeds',
            '7 Dec, 21:00 · Desk twin · held-out seeds',
            'From deleted 5 Dec, 23:10 · Desk twin · held-out seeds',
            '4 Dec, 10:20 · not part of an evaluation',
        ]);
        expect(within(rows[1]).getByText('6 episodes')).toBeInTheDocument();
        expect(within(rows[1]).getByRole('button', { name: 'Evaluation →' })).toHaveAttribute(
            'href',
            `/projects/${PROJECT}/evaluations/e-2100`
        );
        expect(within(rows[1]).getByRole('button', { name: 'Open' })).toHaveAttribute(
            'href',
            `/projects/${PROJECT}/datasets/recordings/dataset-e-2100`
        );
        // Kept from a deleted evaluation: no link to it.
        expect(within(rows[2]).queryByRole('button', { name: 'Evaluation →' })).not.toBeInTheDocument();
        const orphan = rows[3];
        expect(within(orphan).getByText('Empty')).toBeInTheDocument();
        expect(within(orphan).queryAllByRole('button')).toHaveLength(0);
        expect(within(list).queryByRole('button', { name: /delete/i })).not.toBeInTheDocument();
    });

    it('opens a recording read-only: no episode delete, no task edit, no recording more', async () => {
        const recording = RECORDINGS[1];
        mockApi([]);
        server.use(
            http.get('/api/dataset/{dataset_id}', () => HttpResponse.json(recording.dataset)),
            http.get('/api/dataset/{dataset_id}/episodes', () =>
                HttpResponse.json([getMockedEpisode({ tasks: ['Put the bracket in the green bin'] })])
            ),
            http.get('/api/projects/{project_id}/environments/{environment_id}', () =>
                HttpResponse.json({ id: 'environment-1', name: 'Bench', robots: [], cameras: [] } as never)
            ),
            http.get('/api/dataset/{dataset_id}/episodes/{episode_index}', () =>
                HttpResponse.json(getMockedEpisodeDetail({ tasks: ['Put the bracket in the green bin'], videos: {} }))
            )
        );

        render(
            <Routes>
                <Route path='datasets/recordings/:dataset_id' element={<EvaluationRecordingPage />} />
                <Route
                    path='datasets/recordings/:dataset_id/episodes/:episode_index'
                    element={<EvaluationRecordingPage />}
                />
            </Routes>,
            {
                route: `/projects/${PROJECT}/datasets/recordings/${recording.dataset.id}`,
                path: '/projects/:project_id/*',
            }
        );

        expect(await screen.findByText(/Read-only/)).toBeInTheDocument();
        expect(await screen.findByRole('button', { name: 'Open evaluation →' })).toHaveAttribute(
            'href',
            `/projects/${PROJECT}/evaluations/e-2100`
        );
        expect(await screen.findByLabelText('Episode list')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Add Episode/ })).not.toBeInTheDocument();
        expect(screen.queryByRole('checkbox')).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Edit task' })).not.toBeInTheDocument();
        expect(screen.queryByText(/no cameras/i)).not.toBeInTheDocument();
        expect(await screen.findByText('Put the bracket in the green bin')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Edit task' })).not.toBeInTheDocument();
    });

    it("offers the recordings as the Train picker's second section, and never a model link", async () => {
        const user = userEvent.setup();
        const training = getMockedDataset({ id: 'dataset-train', name: 'bucket sort teleop' });

        render(
            <DatasetPicker
                datasets={[training, MODEL_LINK, RECORDINGS[1].dataset]}
                selectedDataset={null}
                onSelectedDatasetChange={() => undefined}
            />
        );

        await user.click(screen.getByRole('button', { name: /Dataset/ }));
        const listbox = await screen.findByRole('listbox');
        const options = within(listbox)
            .getAllByRole('option')
            .map((option) => option.textContent);
        expect(options).toEqual(['bucket sort teleop', '7 Dec, 21:00 · Desk twin · held-out seeds']);
        expect(within(listbox).getByText('Evaluation recordings')).toBeInTheDocument();
        expect(screen.queryByRole('switch', { name: /Successes only/ })).not.toBeInTheDocument();
    });
});
