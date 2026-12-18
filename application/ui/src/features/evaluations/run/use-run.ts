import { useCallback, useEffect, useRef, useState } from 'react';

import { useQueryClient } from '@tanstack/react-query';

import { $api } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial } from '../../../api/openapi-spec';
import { useProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { errorCode, errorMessage, evaluationInvalidates } from '../api';
import { ItemOutcome, MAX_MULTI_EVAL_ITEMS, trialTargetCount } from '../multi-eval';
import { derivePhase, InFlight, RunPhase, trialModel } from './run-model';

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

/**
 * The run page's controller: the phase (server first, then this page's requests in flight), the readiness of the
 * trial in hand, and every action. Readiness belongs to one attempt of one trial: when the trial in hand changes
 * (saved, skipped, restarted), every check starts over.
 */
/** A new id for one Start, made before it is sent (``[A-Za-z0-9_-]{8,48}``). */
const newRequestId = () => crypto.randomUUID().replaceAll('-', '');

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

    // Load what the next trial needs while the operator resets: the server opens the recording and loads the model,
    // and answers with the token Start must name. Every trial in hand is prepared, model loaded or not: the token
    // binds this follower, environment load, session, model and recording, and goes stale when any of them changes.
    const [load, setLoad] = useState<{ key: string; load: ModelLoad; token: string | null } | null>(null);
    const [retries, setRetries] = useState(0);
    const session_id = state?.session_id ?? null;
    const canPrepare =
        phase.kind === 'between' && session_id !== null && state?.environment != null && model !== undefined;
    const prepareKey =
        canPrepare && trial && model
            ? [
                  session_id,
                  state?.environment?.environment_id,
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
        if (prepareKey === null || requested.current === prepareKey || trial === null || session_id === null) {
            return;
        }
        requested.current = prepareKey;
        setLoad({ key: prepareKey, load: { status: 'loading', since: Date.now() }, token: null });
        prepareRef
            .current({ params: path(trial.index), body: { session_id } })
            .then((prepared) => setLoad({ key: prepareKey, load: { status: 'ready' }, token: prepared.prepare_token }))
            .catch((error: unknown) => {
                if (errorCode(error) === 'trial_not_pending') {
                    void queryClient.invalidateQueries({ queryKey: ['get', EVALUATION] });
                    return;
                }
                // Another session still has this evaluation's recording open, or copies it back.
                const message =
                    errorCode(error) === 'recording_in_use'
                        ? 'The recording is still open in another session'
                        : errorMessage(error, 'The model did not load');
                setLoad({ key: prepareKey, load: { status: 'failed', message }, token: null });
            });
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [prepareKey, session_id]);
    const prepareToken = load !== null && load.key === prepareKey ? load.token : null;
    const modelLoad: ModelLoad =
        load !== null && load.key === prepareKey
            ? load.load
            : canPrepare
              ? { status: 'loading', since: null }
              : { status: 'idle' };

    // The session still saves the last episode (``409 session_busy``): Start waits, quietly, until the server's live
    // trial has cleared and a moment has passed for the save to finish.
    const [isWaitingForSave, setIsWaitingForSave] = useState(false);
    /** Start was refused for want of a fresh follower reading (``follower_stale``): blocked until Reconnect. */
    const [followerStale, setFollowerStale] = useState(false);
    /** A Start left its episode open (``episode_open``): nothing starts again in this session. */
    const [mustEndSession, setMustEndSession] = useState(false);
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
            prepareToken === null ||
            inFlight.starting !== null ||
            isWaitingForSave
        ) {
            return;
        }
        const index = trial.index;
        // Made here, before sending, and kept: a stop naming it wins even if it reaches the server first.
        const request_id = newRequestId();
        ourStart.current = { index, request_id, session_id, attempt: null };
        setInFlight((current) => ({ ...current, starting: index }));
        setStartError(null);
        const request = start
            .mutateAsync({
                params: path(index),
                body: { session_id, attempt: trial.attempt ?? 0, request_id, prepare_token: prepareToken },
            })
            .then((started: SchemaEvaluationTrial) => {
                if (ourStart.current?.request_id === request_id) {
                    ourStart.current = { ...ourStart.current, attempt: started.attempt ?? null };
                }
                if (started.started_at) {
                    setAcked({ index, attempt: started.attempt ?? 0, at: started.started_at });
                }
                return started;
            })
            .catch((error: unknown) => {
                // A refused Start is no trial of ours: a later stop must not name it.
                if (ourStart.current?.request_id === request_id) {
                    ourStart.current = null;
                }
                const code = errorCode(error);
                if (code === 'episode_open') {
                    // The Start timed out and its episode could not be discarded: no retry, only End session.
                    setMustEndSession(true);
                    setStartError('Its recording is still open · end the session');
                } else if (code === 'session_busy') {
                    setIsWaitingForSave(true);
                } else if (code === 'follower_stale') {
                    // No fresh robot reading: Start waits for Reconnect.
                    setFollowerStale(true);
                } else if (code === 'environment_mismatch' || code === 'model_not_ready') {
                    // The robot, model or session changed since Prepare (the token is stale): say so, and prepare
                    // again at once; nothing drives the arm, so that is safe.
                    setStartError('The robot changed since this trial was prepared · preparing again');
                    setRetries((value) => value + 1);
                } else if (
                    code !== 'start_expired' &&
                    code !== 'start_cancelled' &&
                    code !== 'hold_unconfirmed' &&
                    // The session departs (a leave or Finish is holding the arm): Start stays off until Resume.
                    code !== 'session_departing' &&
                    stopping.current === null
                ) {
                    // An expired or cancelled Start (a stop won) is back to Ready, unscored, with nothing to say; one
                    // whose hold was not confirmed stays Stopping… on the server's live trial.
                    setStartError(errorMessage(error, 'The trial did not start'));
                }
                return null;
            })
            .finally(() => {
                startRequest.current = null;
                setInFlight((current) => ({ ...current, starting: null }));
            });
        startRequest.current = { index, request };
        await request;
    };

    /** The stop request in flight: every way out of the page waits for it (it answers once the arm is held). */
    const stopping = useRef<Promise<void> | null>(null);
    const startRequest = useRef<{ index: number; request: Promise<SchemaEvaluationTrial | null> } | null>(null);
    /** This page's last Start: its request id names it to a stop, before and after it is acknowledged. */
    const ourStart = useRef<{
        index: number;
        request_id: string;
        session_id: string;
        attempt: number | null;
    } | null>(null);
    /** The attempt a stop is about, once known (a stop during Starting… learns it from the Start's answer). */
    const stopAttempt = useRef(0);
    const stop = (send: () => Promise<unknown>, index: number, attempt: number) => {
        stopAttempt.current = attempt;
        if (stopping.current !== null) {
            return stopping.current;
        }
        setInFlight((current) => ({ ...current, stopping: index }));
        const request = send()
            .then(() => undefined)
            // A stop the server refused, or a hold the arm did not confirm, is still Stopping… for that attempt (no
            // message: End session is offered after 5 s); it clears once the server moves the trial on.
            .catch(() => {
                setInFlight((current) => ({ ...current, unheld: { index, attempt: stopAttempt.current } }));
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
        const attempt = evaluation.live?.index === trial.index ? evaluation.live.attempt : (trial.attempt ?? 0);
        return stop(
            () => score.mutateAsync({ params: path(trial.index), body: { result, attempt } }),
            trial.index,
            trial.attempt ?? 0
        );
    };
    /**
     * Esc, and Stop and leave: hold, discard, unscored (the trial runs again). A trial this page started is named by
     * its Start's request id (with the session), so a stop during Starting… wins at once, even before the Start
     * lands; another tab's trial by its attempt. Never ``{attempt: 0}``.
     */
    const abortTrial = () => {
        if (!isLive || trial === null) {
            return stopping.current;
        }
        const index = trial.index;
        const live = evaluation.live?.index === index ? evaluation.live : null;
        const attempt = live?.attempt ?? trial.attempt ?? 0;
        const own = ourStart.current?.index === index ? ourStart.current : null;
        // Our Start still in flight (the server shows no other session's): its request id wins even before it lands.
        // Once the server shows the live attempt and session, those name the trial, whoever started it.
        const isOwnInFlight =
            own !== null && own.attempt === null && (live === null || live.session_id === own.session_id);
        const body = isOwnInFlight
            ? { request_id: own.request_id, session_id: own.session_id }
            : live !== null && live.attempt >= 1
              ? { attempt: live.attempt, session_id: live.session_id }
              : attempt >= 1
                ? { attempt }
                : null;
        const send = async () => {
            if (body === null) {
                throw new Error('No Start or attempt to name');
            }
            try {
                await abort.mutateAsync({ params: path(index), body });
            } catch (error) {
                if (errorCode(error) !== 'start_mismatch') {
                    throw error;
                }
                // Our id is not the Start that runs this trial: read live again, and stop the one the server names.
                ourStart.current = null;
                const fresh = await queryClient.fetchQuery({
                    ...$api.queryOptions('get', EVALUATION, { params: { path: { project_id, evaluation_id } } }),
                    staleTime: 0,
                });
                const now = fresh.live?.index === index ? fresh.live : null;
                if (now === null || now.attempt < 1) {
                    return;
                }
                await abort.mutateAsync({
                    params: path(index),
                    body: { attempt: now.attempt, session_id: now.session_id },
                });
            }
        };
        return stop(send, index, attempt);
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

    const setVibeScore = (vibe_score: number | null) => {
        if (phase.kind !== 'running' || trial === null) {
            return;
        }
        void annotate.mutateAsync({
            params: path(trial.index),
            body: {
                attempt: trial.attempt ?? 0,
                vibe_score,
            },
        });
    };

    const [optimisticItems, setOptimisticItems] = useState<{ key: string; items: ItemOutcome[] } | null>(null);
    const liveItemKey = trial !== null ? `${trial.index}:${trial.attempt ?? 0}` : null;
    const liveItemOutcomes: ItemOutcome[] =
        liveItemKey !== null && optimisticItems !== null && optimisticItems.key === liveItemKey
            ? optimisticItems.items
            : (trial?.item_outcomes ?? []).filter((o): o is ItemOutcome => o === 'success' || o === 'fail');

    const finishMultiTrial = (explicitItems?: ItemOutcome[]) => {
        if (phase.kind !== 'running' || trial === null) {
            return null;
        }
        const attempt = evaluation.live?.index === trial.index ? evaluation.live.attempt : (trial.attempt ?? 0);
        const items = explicitItems ?? liveItemOutcomes;
        return stop(
            () =>
                score.mutateAsync({
                    params: path(trial.index),
                    body: { result: null, attempt, item_outcomes: items },
                }),
            trial.index,
            trial.attempt ?? 0
        );
    };

    const tallyItem = (outcome: ItemOutcome) => {
        if (phase.kind !== 'running' || trial === null || evaluation.multi_eval == null || liveItemKey === null) {
            return;
        }
        const target = trialTargetCount(evaluation.multi_eval, trial.scene_id);
        const cap = target ?? MAX_MULTI_EVAL_ITEMS;
        if (liveItemOutcomes.length >= cap) {
            return;
        }
        const next: ItemOutcome[] = [...liveItemOutcomes, outcome];
        setOptimisticItems({ key: liveItemKey, items: next });
        if (target !== null && next.length >= target) {
            void finishMultiTrial(next);
            return;
        }
        const attempt = evaluation.live?.index === trial.index ? evaluation.live.attempt : (trial.attempt ?? 0);
        void annotate.mutateAsync({
            params: path(trial.index),
            body: {
                attempt,
                item_outcomes: next,
            },
        });
    };

    const undoItem = () => {
        if (phase.kind !== 'running' || trial === null || evaluation.multi_eval == null || liveItemKey === null) {
            return;
        }
        if (liveItemOutcomes.length === 0) {
            return;
        }
        const next = liveItemOutcomes.slice(0, -1);
        setOptimisticItems({ key: liveItemKey, items: next });
        const attempt = evaluation.live?.index === trial.index ? evaluation.live.attempt : (trial.attempt ?? 0);
        void annotate.mutateAsync({
            params: path(trial.index),
            body: {
                attempt,
                item_outcomes: next,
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
        followerStale,
        mustEndSession,
        /** Reconnect asked for after ``follower_stale``: Start may try again. */
        clearFollowerStale: () => setFollowerStale(false),
        startedAt: phase.kind === 'running' || phase.kind === 'stopping' ? startedAt : null,
        startTrial,
        scoreTrial,
        abortTrial,
        /** The stop request in flight, if any: what a leave waits for. */
        pendingStop: () => stopping.current,
        toggleLabel,
        setVibeScore,
        liveItemOutcomes,
        tallyItem,
        undoItem,
        finishMultiTrial,
        skipModel,
        finishEarly,
    };
};

export type RunController = ReturnType<typeof useRun>;
