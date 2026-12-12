import { beforeEach, describe, expect, it } from '@rstest/core';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { Route, Routes } from 'react-router';

import { SchemaEvaluation, SchemaEvaluationTrial } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import {
    getMockedEvaluation,
    getMockedEvaluationSummary,
    getMockedEvaluationTrial,
    getMockedModelResult,
    getMockedScene,
} from '../../../test-utils/mocks/mock-evaluation';
import { render } from '../../../test-utils/render';
import { Score } from '../../models/shared/score';
import { formatWhen } from '../format';
import { EvaluationsLayout } from '../list/evaluations-layout';
import { ResultsPage } from './results-page';
import { THUMBNAIL_RETRY } from './results-view';

const MODELS = [
    { model_id: 'model-a', backend: 'openvino', device: 'auto', variant: 'original' as const, name: 'pi05 SPS (s26c)' },
];
const SCENES = [1, 2, 3].map((n) => getMockedScene({ id: `s${n}`, name: `Scene ${n}`, photo: null }));
const SCORED = (index: number, extra: Partial<SchemaEvaluationTrial> = {}) =>
    getMockedEvaluationTrial({
        index,
        model_id: 'model-a',
        scene_id: SCENES[index % 3].id,
        status: 'scored',
        result: 'success',
        attempt: 1,
        episode_index: index,
        started_at: '2026-12-07T21:00:00Z',
        ended_at: '2026-12-07T21:00:42Z',
        ...extra,
    });
const PENDING = (index: number, extra: Partial<SchemaEvaluationTrial> = {}) =>
    getMockedEvaluationTrial({ index, model_id: 'model-a', scene_id: SCENES[index % 3].id, ...extra });

const renderResults = (evaluation: SchemaEvaluation, results = [getMockedModelResult({ model_id: 'model-a' })]) => {
    const deletes: string[] = [];
    server.use(
        http.get('/api/projects/{project_id}/evaluations', () =>
            HttpResponse.json([getMockedEvaluationSummary(evaluation)])
        ),
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => HttpResponse.json(evaluation)),
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}/results', () =>
            HttpResponse.json({ evaluation_id: evaluation.id ?? '', cells: [], models: results })
        ),
        http.get('/api/projects/{project_id}/environments', () => HttpResponse.json([])),
        http.get('/api/dataset/{dataset_id}/episodes/{episode_index}', () => new HttpResponse(null, { status: 404 }) as never),
        http.delete('/api/projects/{project_id}/evaluations/{evaluation_id}', ({ request }) => {
            deletes.push(new URL(request.url).search);
            return new HttpResponse(null, { status: 204 }) as never;
        })
    );
    render(
        <Routes>
            <Route path='evaluations' element={<EvaluationsLayout />}>
                <Route path=':evaluation_id' element={<ResultsPage />} />
            </Route>
        </Routes>,
        { route: `/projects/project-1/evaluations/${evaluation.id}`, path: '/projects/:project_id/*' }
    );
    return { deletes };
};

const evaluationOf = (trials: SchemaEvaluationTrial[], extra: Partial<SchemaEvaluation> = {}) =>
    getMockedEvaluation({ models: MODELS, scenes: SCENES, trials, dataset_id: 'dataset-eval', ...extra });

describe('Results', () => {
    beforeEach(() => {
        THUMBNAIL_RETRY.ms = 20;
        THUMBNAIL_RETRY.times = 2;
    });

    it('fills a still in without a reload once its recording is saved', async () => {
        renderResults(evaluationOf([SCORED(0, { episode_index: 3 }), PENDING(1), PENDING(2)]));

        const still = await screen.findByRole('img', { name: 'Trial 01' });
        fireEvent.error(still);
        expect(within(screen.getByTestId('trial-01')).getByTestId('still-pending')).toBeInTheDocument();
        const retry = await within(screen.getByTestId('trial-01')).findByRole('img', { name: 'Trial 01' });
        fireEvent.load(retry);
        expect(retry.getAttribute('src')).toContain('/episodes/3/thumbnail');
        expect(within(screen.getByTestId('trial-01')).queryByText('No preview')).not.toBeInTheDocument();
    });

    it('dates an evaluation by when Start was pressed, everywhere', async () => {
        renderResults(
            evaluationOf([SCORED(0), PENDING(1), PENDING(2)], {
                created_at: '2026-12-08T14:14:00Z',
                started_at: '2026-12-08T14:21:00Z',
            })
        );

        const pressed = formatWhen('2026-12-08T14:14:00Z');
        expect(await screen.findByRole('heading', { level: 1 })).toHaveTextContent(pressed);
        const rail = screen.getByRole('navigation', { name: 'Evaluations' });
        expect(within(rail).getByText(pressed)).toBeInTheDocument();
        expect(screen.queryByText(formatWhen('2026-12-08T14:21:00Z'))).not.toBeInTheDocument();
    });

    it('reads an unfinished run as successes and trials run, never a rate, in the grid and the rail', async () => {
        renderResults(evaluationOf([SCORED(0), PENDING(1), PENDING(2)], { status: 'running' }));

        const grid = await screen.findByRole('table', { name: 'Results' });
        expect(within(grid).getByTestId('model-score')).toHaveTextContent('1 success · 1 of 3 run');
        expect(within(grid).getByTestId('model-score')).not.toHaveTextContent('%');
        const rail = screen.getByRole('navigation', { name: 'Evaluations' });
        expect(within(rail).getByLabelText('1 success · 1 of 3 run')).toBeInTheDocument();
        expect(within(rail).getByText('Unfinished')).toBeInTheDocument();
    });

    it('says Finished early with what ran in the grid, the rail and Models', async () => {
        const trials = [SCORED(0), ...Array.from({ length: 11 }, (_, index) => PENDING(index + 1))];
        renderResults(evaluationOf(trials, { status: 'finished', finished_early: true }));

        const grid = await screen.findByRole('table', { name: 'Results' });
        expect(within(grid).getByTestId('model-score')).toHaveTextContent('Finished early');
        expect(within(grid).getByTestId('model-score')).toHaveTextContent('1 success · 1 of 12 run');
        const rail = screen.getByRole('navigation', { name: 'Evaluations' });
        expect(within(rail).getByText('Finished early')).toBeInTheDocument();
        expect(within(rail).getByLabelText('1 success · 1 of 12 run')).toBeInTheDocument();

        render(
            <Score
                score={{
                    evaluation_id: 'e',
                    evaluation_at: null,
                    finished: true,
                    finished_early: true,
                    successes: 1,
                    n: 1,
                    planned: 12,
                    trained_on_set: false,
                }}
            />
        );
        const models = await screen.findAllByTestId('score');
        expect(models.at(-1)).toHaveTextContent('1 success · 1 of 12 runFinished early');
    });

    it('marks a trial whose recording was lost as stopped once, unscored', async () => {
        renderResults(
            evaluationOf([SCORED(0), PENDING(1, { status: 'stopped', ended_by: 'recording_lost', result: null })])
        );
        expect(within(await screen.findByTestId('trial-02')).getByText('Stopped once')).toBeInTheDocument();
    });

    it('marks a trial stopped once, and one that ran again after a stop', async () => {
        renderResults(evaluationOf([SCORED(0, { aborts: 1 }), PENDING(1, { aborts: 1 }), PENDING(2)]));

        expect(within(await screen.findByTestId('trial-01')).getByText('Restarted')).toBeInTheDocument();
        expect(within(screen.getByTestId('trial-02')).getByText('Stopped once')).toBeInTheDocument();
    });

    it('shows each trial its own episode still, No preview when there is none, No recording without an episode', async () => {
        renderResults(evaluationOf([SCORED(0, { episode_index: 3 }), SCORED(1, { episode_index: 4 }), PENDING(2)]));

        const first = await screen.findByRole('img', { name: 'Trial 01' });
        expect(first.getAttribute('src')).toContain('/api/dataset/dataset-eval/episodes/3/thumbnail');
        const second = screen.getByRole('img', { name: 'Trial 02' });
        expect(second.getAttribute('src')).toContain('/episodes/4/thumbnail');
        // Missing at first (the recording is not finalized yet): a neutral tile, asked for again, then No preview.
        fireEvent.error(second);
        expect(within(screen.getByTestId('trial-02')).getByTestId('still-pending')).toBeInTheDocument();
        expect(within(screen.getByTestId('trial-02')).queryByText('No preview')).not.toBeInTheDocument();
        for (let attempt = 2; attempt <= THUMBNAIL_RETRY.times + 1; attempt++) {
            await waitFor(() =>
                expect(
                    within(screen.getByTestId('trial-02')).getByRole('img', { name: 'Trial 02' }).getAttribute('src')
                ).toContain(`try=${attempt}`)
            );
            fireEvent.error(within(screen.getByTestId('trial-02')).getByRole('img', { name: 'Trial 02' }));
        }
        expect(await within(screen.getByTestId('trial-02')).findByText('No preview')).toBeInTheDocument();
        expect(within(screen.getByTestId('trial-03')).getByText('No recording')).toBeInTheDocument();
    });

    it('opens an older trial read only, and only the editable one with Edit, and its start pose', async () => {
        renderResults(
            evaluationOf([
                SCORED(0, { editable: false }),
                SCORED(1, {
                    editable: true,
                    start_pose_offset: {
                        unit: 'deg',
                        max: 6.2,
                        worst: 'shoulder_lift',
                        joints: { shoulder_lift: 6.2 },
                    },
                }),
                PENDING(2),
            ])
        );

        await userEvent.click(await screen.findByTestId('trial-01'));
        let sheet = await screen.findByRole('dialog');
        expect(within(sheet).queryByRole('button', { name: 'Edit' })).not.toBeInTheDocument();
        expect(within(sheet).getByTestId('start-pose')).toHaveTextContent('Start pose · Not measured');
        await userEvent.click(within(sheet).getByRole('button', { name: 'Close' }));
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());

        await userEvent.click(screen.getByTestId('trial-02'));
        sheet = await screen.findByRole('dialog');
        expect(within(sheet).getByRole('button', { name: 'Edit' })).toBeInTheDocument();
        expect(within(sheet).getByTestId('start-pose')).toHaveTextContent('6° from the start pose · Shoulder');
    });

    it('marks a model trained on this set', async () => {
        renderResults(evaluationOf([SCORED(0), PENDING(1), PENDING(2)]), [
            getMockedModelResult({ model_id: 'model-a', trained_on_set: true }),
        ]);

        expect(await screen.findByText('Trained on this set')).toBeInTheDocument();
    });

    it('deletes an evaluation only keeping its recordings', async () => {
        const { deletes } = renderResults(evaluationOf([SCORED(0), SCORED(1), SCORED(2)], { status: 'finished' }));
        await userEvent.click(await screen.findByRole('button', { name: 'More' }));
        await userEvent.click(await screen.findByRole('menuitem', { name: 'Delete…' }));

        const dialog = await screen.findByRole('alertdialog');
        expect(
            within(dialog)
                .getAllByRole('button')
                .map((button) => button.textContent)
        ).toEqual(['Cancel', 'Delete, keep recordings']);
        await userEvent.click(within(dialog).getByRole('button', { name: 'Delete, keep recordings' }));
        await waitFor(() => expect(deletes).toEqual(['?recordings=keep']));
    });

    it('opens the Ghost Replay comparison dialog for scenes with 2+ recorded trials', async () => {
        const twoModels = [
            ...MODELS,
            {
                model_id: 'model-b',
                backend: 'openvino',
                device: 'auto',
                variant: 'original' as const,
                name: 'Variant B 30k',
            },
        ];
        server.use(
            http.get('/api/dataset/{dataset_id}', () =>
                HttpResponse.json({
                    id: 'dataset-eval',
                    name: 'Eval recordings',
                    environment_id: null,
                    read_only: false,
                } as never)
            ),
            http.get('/api/dataset/{dataset_id}/episodes/{episode_index}', ({ params }) =>
                HttpResponse.json({
                    episode_index: Number(params.episode_index),
                    length: 150,
                    fps: 30,
                    tasks: ['Pour vial'],
                    actions: [
                        [10, 20],
                        [15, 25],
                    ],
                    action_keys: ['left_elbow.pos', 'right_elbow.pos'],
                    videos: {
                        'observation.images.overhead': { start: 0, end: 5, path: 'videos/overhead.mp4' },
                    },
                })
            )
        );
        renderResults(
            evaluationOf(
                [
                    SCORED(0, { model_id: 'model-a', scene_id: 's1', episode_index: 0, result: 'success' }),
                    SCORED(1, { model_id: 'model-b', scene_id: 's1', episode_index: 1, result: 'fail' }),
                    SCORED(2, { model_id: 'model-a', scene_id: 's2', episode_index: 2, result: 'success' }),
                ],
                { models: twoModels, status: 'finished' }
            ),
            [
                getMockedModelResult({ model_id: 'model-a' }),
                getMockedModelResult({ model_id: 'model-b' }),
            ]
        );

        const compareBtn = await screen.findByRole('button', { name: 'Ghost replay Scene 1' });
        expect(compareBtn).toHaveTextContent('Ghost replay (2)');
        expect(screen.queryByRole('button', { name: 'Ghost replay Scene 2' })).not.toBeInTheDocument();

        await userEvent.click(compareBtn);
        const dialog = await screen.findByRole('dialog');
        expect(within(dialog).getByTestId('scene-ghost-replay')).toBeInTheDocument();
        expect(await within(dialog).findByText('pi05 SPS (s26c)')).toBeInTheDocument();
        expect(within(dialog).getByText('Variant B 30k')).toBeInTheDocument();
        expect(within(dialog).getByRole('button', { name: 'Motion Diff' })).toHaveAttribute('aria-pressed', 'true');
        expect(within(dialog).getByLabelText('Highlight behavior')).toHaveValue('solo');
    });
});
