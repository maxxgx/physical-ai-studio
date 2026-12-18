import { describe, expect, it, rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { createFakeSession } from '../../../test-utils/fake-runtime-session';
import { getMockedEvaluation, getMockedEvaluationTrial } from '../../../test-utils/mocks/mock-evaluation';
import { getMockedSessionState } from '../../../test-utils/mocks/mock-observation';
import { render } from '../../../test-utils/render';
import { ArmPillKind, RunPanel } from './run-panel';
import { RunController } from './use-run';

const trial = getMockedEvaluationTrial({ index: 0, model_id: 'model-a', scene_id: 's1' });
const evaluation = getMockedEvaluation({ trials: [trial] });

/** A run waiting on trial 01 whose model did not load. */
const run = {
    phase: { kind: 'between', trial },
    trial,
    model: evaluation.models[0],
    modelLoad: { status: 'failed', message: 'compile failed' },
    retryLoad: rs.fn(),
    sceneReady: false,
    setSceneReady: rs.fn(),
    startError: null,
    isWaitingForSave: false,
    startedAt: null,
    startTrial: rs.fn(),
    scoreTrial: rs.fn(),
    abortTrial: rs.fn(),
    pendingStop: () => null,
    toggleLabel: rs.fn(),
    skipModel: rs.fn(),
    finishEarly: rs.fn(),
} as unknown as RunController;

const renderPanel = (restPill: ArmPillKind) => {
    server.use(
        http.get('/api/projects/{project_id}/robots/{robot_id}', () =>
            HttpResponse.json({ id: 'robot-1', name: 'reBot', type: 'real_arm' } as never)
        ),
        http.get('/api/robots/catalog', () => HttpResponse.json([{ type: 'real_arm', simulation: null }] as never))
    );
    const session = createFakeSession(getMockedSessionState());
    return render(
        <session.Provider>
            <RunPanel
                evaluation={evaluation}
                run={run}
                restPill={restPill}
                armReady
                isCovered={false}
                onUncover={rs.fn()}
                onEdit={rs.fn()}
                onNote={rs.fn()}
                onRunAgain={rs.fn()}
            />
        </session.Provider>,
        {
            route: '/projects/project-1/evaluations/evaluation-1/run',
            path: '/projects/:project_id/evaluations/:evaluation_id/run',
        }
    );
};

describe('RunPanel', () => {
    it('offers Retry and Skip its trials for a model that did not load', async () => {
        renderPanel('held');
        expect(await screen.findByTestId('load-failed')).toHaveTextContent('compile failed');
    });

    it('shows no load failure while the session ends', async () => {
        renderPanel('ending');
        expect(await screen.findByRole('heading', { name: 'Prepare trial 01' })).toBeInTheDocument();
        expect(screen.queryByTestId('load-failed')).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Skip its trials' })).not.toBeInTheDocument();
    });

    it('renders multi-eval live tally card and +1 Success / +1 Fail / Finish controls while running', async () => {
        const runningTrial = getMockedEvaluationTrial({
            index: 0,
            model_id: 'model-a',
            scene_id: 's1',
            status: 'running',
            attempt: 1,
            item_outcomes: ['success', 'fail'],
        });
        const multiEval = getMockedEvaluation({
            multi_eval: { target_count: 5, scene_counts: {} },
            trials: [runningTrial],
        });
        const multiRun = {
            ...run,
            phase: { kind: 'running', trial: runningTrial, live: null },
            trial: runningTrial,
            liveItemOutcomes: ['success', 'fail'],
            tallyItem: rs.fn(),
            undoItem: rs.fn(),
            finishMultiTrial: rs.fn(),
        } as unknown as RunController;
        server.use(
            http.get('/api/projects/{project_id}/robots/{robot_id}', () =>
                HttpResponse.json({ id: 'robot-1', name: 'reBot', type: 'real_arm' } as never)
            ),
            http.get('/api/robots/catalog', () => HttpResponse.json([{ type: 'real_arm', simulation: null }] as never))
        );
        const session = createFakeSession(getMockedSessionState());
        render(
            <session.Provider>
                <RunPanel
                    evaluation={multiEval}
                    run={multiRun}
                    restPill='held'
                    armReady
                    isCovered={false}
                    onUncover={rs.fn()}
                    onEdit={rs.fn()}
                    onNote={rs.fn()}
                    onRunAgain={rs.fn()}
                />
            </session.Provider>,
            {
                route: '/projects/project-1/evaluations/evaluation-1/run',
                path: '/projects/:project_id/evaluations/:evaluation_id/run',
            }
        );
        expect(await screen.findByTestId('multi-tally-card')).toHaveTextContent('1 / 5 ok');
        expect(screen.getByRole('button', { name: /\+1 Success/i })).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /\+1 Fail/i })).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /Finish trial \(1\/5\)/i })).toBeInTheDocument();
    });
});
