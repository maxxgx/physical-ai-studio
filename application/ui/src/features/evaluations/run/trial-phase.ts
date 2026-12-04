import {
    SchemaEvaluation,
    SchemaEvaluationModel,
    SchemaEvaluationTrial,
    SchemaScene,
    SchemaSessionState,
} from '../../../api/openapi-spec';

/** Where the run loop is: Reset → Start trial → Score → Reset, and what interrupts it. */
export type Phase =
    | { kind: 'complete' }
    | { kind: 'disconnected'; trial: SchemaEvaluationTrial | null }
    | { kind: 'running'; trial: SchemaEvaluationTrial }
    | { kind: 'scoring'; trial: SchemaEvaluationTrial; timedOut: boolean }
    | { kind: 'interrupted'; trial: SchemaEvaluationTrial }
    | { kind: 'saving'; trial: SchemaEvaluationTrial }
    | { kind: 'saveFailed'; trial: SchemaEvaluationTrial; message: string }
    | { kind: 'starting'; trial: SchemaEvaluationTrial; loadingModel: boolean }
    | { kind: 'returning'; trial: SchemaEvaluationTrial | null }
    | { kind: 'paused'; trial: SchemaEvaluationTrial }
    | { kind: 'swap'; trial: SchemaEvaluationTrial; since: number | null }
    | { kind: 'loadFailed'; trial: SchemaEvaluationTrial; reason: string }
    | { kind: 'reset'; trial: SchemaEvaluationTrial; whyNotReady: string | null };

export interface PhaseInput {
    evaluation: SchemaEvaluation;
    state: SchemaSessionState | null;
    environmentFailure: string | null;
    /** The trial whose start request is in flight. */
    starting: number | null;
    /** The trial whose outcome request is in flight. */
    saving: number | null;
    saveError: { index: number; message: string } | null;
    loadError: string | null;
    /** When the model the next trial needs started loading, while it loads. */
    modelLoadingSince: number | null;
    isPaused: boolean;
}

/** Whether the session has the trial's model loaded as the evaluation asks for it (as the backend checks). */
export const isModelLoaded = (state: SchemaSessionState | null, model: SchemaEvaluationModel | undefined) => {
    const loaded = state?.model;
    if (loaded == null || model === undefined) {
        return false;
    }
    return (
        loaded.model_id === model.model_id &&
        loaded.backend === model.backend &&
        (loaded.variant ?? 'original') === (model.variant ?? 'original') &&
        (model.device === 'auto' || model.device === loaded.device)
    );
};

export const trialModel = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial | null | undefined) =>
    trial ? evaluation.models.find((model) => model.model_id === trial.model_id) : undefined;

export const trialScene = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial | null | undefined) =>
    trial ? evaluation.scenes.find((scene: SchemaScene) => scene.id === trial.scene_id) : undefined;

/** The trial running or waiting for its score, else the next to run. */
export const focusTrial = (evaluation: SchemaEvaluation): SchemaEvaluationTrial | null => {
    const trials = evaluation.trials ?? [];
    const index = evaluation.current_trial ?? evaluation.next_trial;
    return index == null ? null : (trials[index] ?? null);
};

const isConnected = (state: SchemaSessionState | null, environmentFailure: string | null) =>
    state !== null && state.environment != null && environmentFailure === null;

/** Why a trial cannot start now, or ``null`` once reset control, the model and the recording are confirmed. */
export const whyNotStartable = (
    evaluation: SchemaEvaluation,
    trial: SchemaEvaluationTrial,
    state: SchemaSessionState | null
): string | null => {
    if (state?.control?.type === 'model' || state?.control?.type === 'autopilot') {
        return 'Returning control to the operator…';
    }
    if (state?.dataset?.is_recording) {
        return 'An episode is being recorded in the session; save or discard it first.';
    }
    if (state?.dataset?.dataset_id !== evaluation.dataset_id) {
        return 'Opening the evaluation dataset…';
    }
    if (!isModelLoaded(state, trialModel(evaluation, trial))) {
        return `Loading ${trialModel(evaluation, trial)?.name ?? 'the model'}…`;
    }
    return null;
};

/** The run loop's phase, from the evaluation as last read, the session, and what this screen has in flight. */
export const derivePhase = ({
    evaluation,
    state,
    environmentFailure,
    starting,
    saving,
    saveError,
    loadError,
    modelLoadingSince,
    isPaused,
}: PhaseInput): Phase => {
    const trials = evaluation.trials ?? [];
    const current = evaluation.current_trial != null ? trials[evaluation.current_trial] : undefined;
    const next = evaluation.next_trial != null ? trials[evaluation.next_trial] : undefined;
    const connected = isConnected(state, environmentFailure);

    if (saving !== null && trials[saving] !== undefined) {
        return { kind: 'saving', trial: trials[saving] };
    }
    const failed = saveError !== null ? trials[saveError.index] : undefined;
    const interrupted = failed?.status === 'stopped' && failed.ended_by === 'session_closed';
    if (saveError !== null && failed !== undefined && failed.status !== 'scored' && !interrupted) {
        return { kind: 'saveFailed', trial: trials[saveError.index], message: saveError.message };
    }
    if (current?.status === 'running') {
        return connected ? { kind: 'running', trial: current } : { kind: 'disconnected', trial: current };
    }
    if (current?.status === 'stopped') {
        // Its session closed under it (the page lost its connection): no episode, so no score; it runs again.
        if (current.ended_by === 'session_closed') {
            return { kind: 'interrupted', trial: current };
        }
        return { kind: 'scoring', trial: current, timedOut: current.ended_by === 'time_limit' };
    }
    if (starting !== null && trials[starting] !== undefined) {
        const trial = trials[starting];
        return { kind: 'starting', trial, loadingModel: !isModelLoaded(state, trialModel(evaluation, trial)) };
    }
    if (evaluation.status === 'finished' || next === undefined) {
        return { kind: 'complete' };
    }
    if (!connected) {
        return { kind: 'disconnected', trial: null };
    }
    if (state?.control?.type === 'model') {
        return { kind: 'returning', trial: next };
    }
    if (isPaused) {
        return { kind: 'paused', trial: next };
    }
    if (!isModelLoaded(state, trialModel(evaluation, next))) {
        if (loadError !== null) {
            return { kind: 'loadFailed', trial: next, reason: loadError };
        }
        return { kind: 'swap', trial: next, since: modelLoadingSince };
    }
    return { kind: 'reset', trial: next, whyNotReady: whyNotStartable(evaluation, next, state) };
};

/** ``mm:ss`` of a non-negative number of seconds, rounded up so 0.2 s left reads 00:01. */
export const formatClock = (seconds: number) => {
    const whole = Math.max(0, Math.ceil(seconds));
    const minutes = Math.floor(whole / 60);
    return `${String(minutes).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`;
};

/** Seconds left of a running trial, from its start and the evaluation's time limit; ``null`` without a limit. */
export const secondsLeft = (trial: SchemaEvaluationTrial, timeLimit: number | null, now: number) => {
    if (timeLimit === null || !trial.started_at) {
        return null;
    }
    return timeLimit - (now - Date.parse(trial.started_at)) / 1000;
};

/** "08" for trial index 7: trials read from 1, two digits as on the booth sheet. */
export const trialNumber = (index: number) => String(index + 1).padStart(2, '0');

/** What the schedule says of the trial on screen in ``phase``, as its control card does; ``null`` for nothing live. */
export const liveTrialOf = (
    phase: Phase,
    left: number | null
): { index: number; label: string; tone: 'running' | 'saving' | 'interrupted' } | null => {
    switch (phase.kind) {
        case 'starting':
            return { index: phase.trial.index, label: 'Starting…', tone: 'running' };
        case 'running':
            return left !== null && left <= 0
                ? { index: phase.trial.index, label: 'Saving…', tone: 'saving' }
                : { index: phase.trial.index, label: 'Running', tone: 'running' };
        case 'saving':
            return { index: phase.trial.index, label: 'Saving…', tone: 'saving' };
        case 'interrupted':
            return { index: phase.trial.index, label: 'Interrupted', tone: 'interrupted' };
        case 'disconnected':
            return phase.trial ? { index: phase.trial.index, label: 'Disconnected', tone: 'interrupted' } : null;
        default:
            return null;
    }
};
