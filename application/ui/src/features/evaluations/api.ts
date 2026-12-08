import { $api, fetchClient } from '../../api/client';
import { getApiErrorMessage } from '../../api/errors';
import { paths, SchemaEvaluation } from '../../api/openapi-spec';
import { QueryKey } from '../../query-client/query-client.interface';

const SCENE_SETS = '/api/projects/{project_id}/scene-sets';
const EVALUATIONS = '/api/projects/{project_id}/evaluations';
const EVALUATION = '/api/projects/{project_id}/evaluations/{evaluation_id}';
const RESULTS = '/api/projects/{project_id}/evaluations/{evaluation_id}/results';

/** How often a running evaluation is read again: its trial ends by the time limit on the server. */
export const LIVE_POLL_MS = 1000;

export const useSceneSets = (project_id: string) =>
    $api.useQuery('get', SCENE_SETS, { params: { path: { project_id } } });

export const useEvaluations = (project_id: string) =>
    $api.useQuery('get', EVALUATIONS, { params: { path: { project_id } } });

/** A trial runs: the time limit ends it on the server, which stops and scores it in one commit. */
const isLive = (evaluation: SchemaEvaluation | undefined) =>
    evaluation?.trials?.some((trial) => trial.status === 'running') ?? false;

/** The evaluation, read again every second while a trial runs. */
export const useEvaluation = (project_id: string, evaluation_id: string | null, { poll = false } = {}) =>
    $api.useQuery(
        'get',
        EVALUATION,
        { params: { path: { project_id, evaluation_id: evaluation_id ?? '' } } },
        {
            enabled: evaluation_id !== null,
            staleTime: 0,
            refetchInterval: (query) => (poll || isLive(query.state.data) ? LIVE_POLL_MS : false),
        }
    );

export const useEvaluationResults = (project_id: string, evaluation_id: string) =>
    $api.useQuery(
        'get',
        RESULTS,
        { params: { path: { project_id, evaluation_id } } },
        { staleTime: 0, refetchInterval: 5000 }
    );

/** What every change to an evaluation or its trials makes stale. */
export const evaluationInvalidates = (project_id: string, evaluation_id: string): QueryKey<paths>[] => [
    ['get', EVALUATION, { params: { path: { project_id, evaluation_id } } }],
    ['get', RESULTS, { params: { path: { project_id, evaluation_id } } }],
    ['get', EVALUATIONS, { params: { path: { project_id } } }],
    // The lineage shows an evaluation's scores: every one of its views (a partial key, any evaluation_id).
    ['get', '/api/projects/{project_id}/models/lineage', { params: { path: { project_id } } }],
];

export const sceneSetInvalidates = (project_id: string): QueryKey<paths>[] => [
    ['get', SCENE_SETS, { params: { path: { project_id } } }],
];

export const scenePhotoUrl = (project_id: string, photo: string) =>
    fetchClient.PATH('/api/projects/{project_id}/scene-photos/{photo}', { params: { path: { project_id, photo } } });

/** The backend's reason, for a toast or an inline message. */
export const errorMessage = (error: unknown, fallback: string) => getApiErrorMessage(error) ?? fallback;

/** The ``error_code`` of an API error, if it has one. */
export const errorCode = (error: unknown) =>
    typeof error === 'object' && error !== null && 'error_code' in error ? String(error.error_code) : null;
