import { useCallback, useEffect, useRef, useState } from 'react';

import { useQueryClient } from '@tanstack/react-query';

import { $api } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial } from '../../../api/openapi-spec';
import { useProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { errorMessage, evaluationInvalidates } from '../api';
import { derivePhase, InFlight, isModelLoaded, RunPhase, trialModel } from './run-model';

const TRIAL = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}';
const EVALUATION = '/api/projects/{project_id}/evaluations/{evaluation_id}';

export type TrialResult = 'success' | 'fail';

/** After the live trial clears, how long Start still waits for a refused start's save to finish. */
export const SAVE_SETTLE_MS = 1500;

/** The model the next trial needs: loading, loaded, or why it could not load. */
export type ModelLoad =
    | { status: 'idle' }
    | { status: 'loading'; since: number | null }
    | { status: 'failed'; message: string }
    | { status: 'ready' };

const errorCode = (error: unknown) =>
    typeof error === 'object' && error !== null && 'error_code' in error ? String(error.error_code) : null;

/**
 * The run page's controller: the phase (server first, then this page's requests in flight), the readiness of the
 * trial in hand, and every action. Readiness belongs to one attempt of one trial: when the trial in hand changes
 * (saved, skipped, restarted), every check starts over.
 */
export const useRun = (evaluation: SchemaEvaluation) => {
    const { project_id } = useProjectId();
    const evaluation_id = evaluation.id ?? '';
    const { state } = useRuntimeSession();
    const queryClient = useQueryClient();
    const [inFlight, setInFlight] = useState<InFlight>({ starting: null, stopping: null, unheld: null });
    const [startError, setStartError] = useState<string | null>(null);
    /** When the Start answer said the trial started (its acknowledgement), before the evaluation is read again. */
    const [acked, setAcked] = useState<{ index: number; attempt: number; at: string } | null>(null);
    const phase: RunPhase = derivePhase(evaluation, inFlight);
    const trial = 'trial' in phase ? phase.trial : null;
    const model = trialModel(evaluation, trial);
    const modelReady = isModelLoaded(state, model);

    // Readiness of the trial in hand, by attempt.
    const readyKey = trial && phase.kind === 'between' ? `${trial.index}:${trial.attempt ?? 0}` : null;
    const [checks, setChecks] = useState<{ key: string | null; scene: boolean }>({ key: null, scene: false });
    const sceneReady = checks.key !== null && checks.key === readyKey && checks.scene;
    const setSceneReady = useCallback((ready: boolean) => setChecks({ key: readyKey, scene: ready }), [readyKey]);

    const meta = { awaits: evaluationInvalidates(project_id, evaluation_id) };
    const prepare = $api.useMutation('post', `${TRIAL}/prepare`);
    const start = $api.useMutation('post', `${TRIAL}/start`, { meta });
    const score = $api.useMutation('post', `${TRIAL}/result`, { meta });
    const abort = $api.useMutation('post', `${TRIAL}/abort`, { meta });
    const annotate = $api.useMutation('patch', TRIAL, {
        meta: { invalidates: evaluationInvalidates(project_id, evaluation_id) },
    });
    const skip = $api.useMutation(
        'post',
        '/api/projects/{project_id}/evaluations/{evaluation_id}/models/{model_id}/skip',
        {
            meta,
        }
    );
    const finish = $api.useMutation('patch', EVALUATION, { meta });
    const path = (index: number) => ({ path: { project_id, evaluation_id, index } });

    // Load what the next trial needs while the operator resets: the server opens the recording and loads the model.
    const [load, setLoad] = useState<{ key: string; load: ModelLoad } | null>(null);
    const [retries, setRetries] = useState(0);
    const session_id = state?.session_id ?? null;
    const canPrepare =
        phase.kind === 'between' && session_id !== null && state?.environment != null && model !== undefined;
    const prepareKey =
        canPrepare && trial && model
            ? [
                  trial.index,
                  trial.attempt ?? 0,
                  model.model_id,
                  model.backend,
                  model.variant,
                  model.device,
                  retries,
              ].join('|')
            : null;
    const requested = useRef<string | null>(null);
    const prepareRef = useRef(prepare.mutateAsync);
    prepareRef.current = prepare.mutateAsync;
    useEffect(() => {
        if (
            prepareKey === null ||
            modelReady ||
            requested.current === prepareKey ||
            trial === null ||
            session_id === null
        ) {
            return;
        }
        requested.current = prepareKey;
        setLoad({ key: prepareKey, load: { status: 'loading', since: Date.now() } });
        prepareRef
            .current({ params: path(trial.index), body: { session_id } })
            .then(() => setLoad({ key: prepareKey, load: { status: 'ready' } }))
            .catch((error: unknown) => {
                if (errorCode(error) === 'trial_not_pending') {
                    void queryClient.invalidateQueries({ queryKey: ['get', EVALUATION] });
                    return;
                }
                setLoad({
                    key: prepareKey,
                    load: { status: 'failed', message: errorMessage(error, 'The model did not load') },
                });
            });
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [prepareKey, modelReady, session_id]);
    const modelLoad: ModelLoad = modelReady
        ? { status: 'ready' }
        : load !== null && load.key === prepareKey
          ? load.load
          : canPrepare
            ? { status: 'loading', since: null }
            : { status: 'idle' };

    // The session still saves the last episode (``409 session_busy``): Start waits, quietly, until the server's live
    // trial has cleared and a moment has passed for the save to finish.
    const [isWaitingForSave, setIsWaitingForSave] = useState(false);
    const liveCleared = evaluation.live == null;
    useEffect(() => {
        if (!isWaitingForSave || !liveCleared) {
            return;
        }
        const timer = window.setTimeout(() => setIsWaitingForSave(false), SAVE_SETTLE_MS);
        return () => window.clearTimeout(timer);
    }, [isWaitingForSave, liveCleared]);

    const startTrial = async () => {
        if (
            phase.kind !== 'between' ||
            trial === null ||
            session_id === null ||
            inFlight.starting !== null ||
            isWaitingForSave
        ) {
            return;
        }
        const index = trial.index;
        setInFlight((current) => ({ ...current, starting: index }));
        setStartError(null);
        try {
            const started: SchemaEvaluationTrial = await start.mutateAsync({
                params: path(index),
                body: { session_id, attempt: trial.attempt ?? 0 },
            });
            if (started.started_at) {
                setAcked({ index, attempt: started.attempt ?? 0, at: started.started_at });
            }
        } catch (error) {
            if (errorCode(error) === 'session_busy') {
                setIsWaitingForSave(true);
            } else {
                setStartError(errorMessage(error, 'The trial did not start'));
            }
        } finally {
            setInFlight((current) => ({ ...current, starting: null }));
        }
    };

    /** The stop request in flight: every way out of the page waits for it (it answers once the arm is held). */
    const stopping = useRef<Promise<void> | null>(null);
    const stop = (send: () => Promise<unknown>, index: number, attempt: number) => {
        if (stopping.current !== null) {
            return stopping.current;
        }
        setInFlight((current) => ({ ...current, stopping: index }));
        const request = send()
            .then(() => undefined)
            // A hold the arm did not confirm is still Stopping… (no message: End session is offered after 5 s).
            .catch((error: unknown) => {
                if (errorCode(error) === 'hold_unconfirmed') {
                    setInFlight((current) => ({ ...current, unheld: { index, attempt } }));
                }
            })
            .finally(() => {
                stopping.current = null;
                setInFlight((current) => ({ ...current, stopping: null }));
            });
        stopping.current = request;
        return request;
    };
    const isLive = phase.kind === 'running' || phase.kind === 'starting';
    const scoreTrial = (result: TrialResult) => {
        if (phase.kind !== 'running' || trial === null) {
            return null;
        }
        return stop(
            () => score.mutateAsync({ params: path(trial.index), body: { result, attempt: trial.attempt ?? 0 } }),
            trial.index,
            trial.attempt ?? 0
        );
    };
    /** Esc, and Stop and leave: hold, discard, unscored (the trial runs again). */
    const abortTrial = () => {
        if (!isLive || trial === null) {
            return stopping.current;
        }
        return stop(
            () => abort.mutateAsync({ params: path(trial.index), body: { attempt: trial.attempt ?? 0 } }),
            trial.index,
            trial.attempt ?? 0
        );
    };

    const toggleLabel = (label_id: string, on: boolean) => {
        if (phase.kind !== 'running' || trial === null) {
            return;
        }
        void annotate.mutateAsync({
            params: path(trial.index),
            body: {
                attempt: trial.attempt ?? 0,
                add_label_ids: on ? [label_id] : [],
                remove_label_ids: on ? [] : [label_id],
            },
        });
    };

    const skipModel = async (model_id: string) => {
        await skip.mutateAsync({ params: { path: { project_id, evaluation_id, model_id } } });
        setLoad(null);
    };

    const finishEarly = () =>
        finish.mutateAsync({ params: { path: { project_id, evaluation_id } }, body: { status: 'finished' } });

    // The clock starts on the acknowledgement: the Start answer's, then the server's.
    const startedAt =
        trial !== null && acked !== null && acked.index === trial.index && acked.attempt === (trial.attempt ?? 0)
            ? acked.at
            : (trial?.started_at ?? null);

    return {
        phase,
        trial,
        model,
        modelLoad,
        retryLoad: () => setRetries((value) => value + 1),
        sceneReady,
        setSceneReady,
        startError,
        /** Start was refused while the last episode still saves: it waits, pending, until the save is done. */
        isWaitingForSave,
        startedAt: phase.kind === 'running' || phase.kind === 'stopping' ? startedAt : null,
        startTrial,
        scoreTrial,
        abortTrial,
        /** The stop request in flight, if any: what a leave waits for. */
        pendingStop: () => stopping.current,
        toggleLabel,
        skipModel,
        finishEarly,
    };
};

export type RunController = ReturnType<typeof useRun>;
