import { act } from '@testing-library/react';
import { HttpResponse } from 'msw';
import { Link, Route, Routes, useLocation } from 'react-router';

import { SchemaAckMessage, SchemaEvaluation, SchemaEvaluationTrial, SchemaSessionState } from '../api/openapi-spec';
import { http } from '../api/utils';
import { RunPage } from '../features/evaluations/run/run-page';
import { WorkspaceRobotProvider } from '../features/evaluations/workspace/evaluate-workspace';
import { server } from '../msw-node-setup';
import { createQueryClient } from '../query-client/query-client';
import { createFakeSession, SentCommand } from './fake-runtime-session';
import { getMockedEvaluation } from './mocks/mock-evaluation';
import { render } from './render';

export const RUN_PROJECT = 'project-1';
export const RUN_EVALUATION = 'evaluation-1';

/** A request held until the test releases it: a stop that is not acknowledged yet, a slow Start. */
export interface Gate {
    promise: Promise<void>;
    release: () => void;
}

export const gate = (): Gate => {
    let release = () => undefined as void;
    const promise = new Promise<void>((resolve) => {
        release = resolve;
    });
    return { promise, release };
};

export interface RunRequest {
    path: string;
    body: unknown;
}

const Location = () => {
    const location = useLocation();
    return <span data-testid='location'>{`${location.pathname}${location.search}`}</span>;
};

interface Answers {
    /** What Start answers with, given the trial it starts (the server marks it running). */
    start?: (trial: SchemaEvaluationTrial) => unknown;
    prepare?: (index: number) => unknown;
    result?: (index: number, body: { result: string; attempt: number }) => unknown;
    abort?: (index: number) => unknown;
    /** End session; ``undefined`` answers 200. */
    end?: () => unknown;
}

/**
 * The run page on a fake session and a stateful mock server: the evaluation the test sets, every request recorded,
 * and answers the test can hold (``gate``) or replace.
 */
/** Every command acknowledged; ``release_and_hold`` with its hold receipt. */
export const defaultAck = (command: SentCommand): SchemaAckMessage => ({
    type: 'ack',
    request_id: 'r',
    ok: true,
    result: command.command === 'release_and_hold' ? { held_at: new Date().toISOString() } : null,
});

export const renderRunPage = ({
    evaluation,
    state,
    simulated = false,
    answers = {},
    ackCommand,
}: {
    evaluation: SchemaEvaluation;
    state: SchemaSessionState | null;
    simulated?: boolean;
    answers?: Answers;
    ackCommand?: (command: SentCommand) => SchemaAckMessage | Promise<SchemaAckMessage>;
}) => {
    let current = evaluation;
    const requests: RunRequest[] = [];
    const queryClient = createQueryClient();
    const trialAt = (index: number) => (current.trials ?? [])[index];
    const json = (body: unknown): never => HttpResponse.json(body as never) as never;

    server.use(
        http.get('/api/projects/{project_id}/evaluations/{evaluation_id}', () => json(current)),
        http.get('/api/projects/{project_id}/evaluations', () => json([current])),
        http.get('/api/projects/{project_id}/robots/{robot_id}', () =>
            json({ id: 'robot-1', name: 'reBot', type: simulated ? 'sim_arm' : 'real_arm' })
        ),
        http.get('/api/robots/catalog', () =>
            json([
                { type: 'sim_arm', simulation: { profile: 'rebot_b601' } },
                { type: 'real_arm', simulation: null },
            ])
        ),
        http.post(
            '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/prepare',
            async ({ params, request }) => {
                const index = Number(params.index);
                requests.push({ path: `prepare ${index}`, body: await request.json() });
                return answers.prepare
                    ? (answers.prepare(index) as never)
                    : json({ trial: trialAt(index), model: state?.model, prepare_token: `token-${index}` });
            }
        ),
        http.post(
            '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/start',
            async ({ params, request }) => {
                const index = Number(params.index);
                requests.push({ path: `start ${index}`, body: await request.json() });
                const started = { ...trialAt(index), status: 'running' as const, started_at: new Date().toISOString() };
                return ((await answers.start?.(started)) ?? json(started)) as never;
            }
        ),
        http.post(
            '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/result',
            async ({ params, request }) => {
                const index = Number(params.index);
                const body = (await request.json()) as { result: string; attempt: number };
                requests.push({ path: `result ${index}`, body });
                return answers.result
                    ? (answers.result(index, body) as never)
                    : json({ ...trialAt(index), result: body.result });
            }
        ),
        http.post(
            '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/abort',
            async ({ params, request }) => {
                const index = Number(params.index);
                requests.push({ path: `abort ${index}`, body: await request.json() });
                return ((await answers.abort?.(index)) ?? json({ ...trialAt(index), status: 'pending' })) as never;
            }
        ),
        http.patch(
            '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}',
            async ({ params, request }) => {
                requests.push({ path: `annotate ${params.index}`, body: await request.json() });
                return json(trialAt(Number(params.index)));
            }
        ),
        http.post(
            '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/reset-scene',
            async ({ params, request }) => {
                requests.push({ path: `reset ${params.index}`, body: await request.json() });
                return json({ arm: 'moved', moved_s: 1, objects: 'seed' });
            }
        ),
        http.post('/api/projects/{project_id}/evaluations/{evaluation_id}/models/{model_id}/skip', ({ params }) => {
            requests.push({ path: `skip ${params.model_id}`, body: null });
            const trials = (current.trials ?? []).map((trial) =>
                trial.model_id === params.model_id && trial.status === 'pending'
                    ? { ...trial, status: 'skipped' as const }
                    : trial
            );
            current = getMockedEvaluation({ ...current, trials });
            return json(current);
        }),
        http.patch('/api/projects/{project_id}/evaluations/{evaluation_id}', async ({ request }) => {
            const body = (await request.json()) as { status?: string };
            requests.push({ path: 'patch evaluation', body });
            current = { ...current, status: 'finished', finished_early: true };
            return json(current);
        }),
        http.post('/api/runtime/sessions/{session_id}/end', async ({ params }) => {
            requests.push({ path: `end ${params.session_id}`, body: null });
            return ((await answers.end?.()) ?? json({ ended_at: new Date().toISOString() })) as never;
        })
    );

    const session = createFakeSession(state, ackCommand ?? defaultAck);
    const view = render(
        <WorkspaceRobotProvider>
            <session.Provider>
                <Routes>
                    <Route path='evaluations/:evaluation_id/run' element={<RunPage />} />
                    <Route path='evaluations/:evaluation_id' element={<h1>Results page</h1>} />
                    <Route path='models' element={<h1>Models page</h1>} />
                </Routes>
                <Location />
                <Link to={`/projects/${RUN_PROJECT}/models`}>Go to models</Link>
            </session.Provider>
        </WorkspaceRobotProvider>,
        {
            route: `/projects/${RUN_PROJECT}/evaluations/${RUN_EVALUATION}/run`,
            path: '/projects/:project_id/*',
            queryClient,
        }
    );

    return {
        ...view,
        requests,
        session,
        queryClient,
        /** The server's evaluation from now on, read again at once. */
        setEvaluation: async (next: SchemaEvaluation) => {
            current = next;
            await act(() => queryClient.invalidateQueries());
        },
        evaluation: () => current,
        /** What the server answers from now on, without telling the page (it reads it again when it does). */
        serve: (next: SchemaEvaluation) => {
            current = next;
        },
    };
};
