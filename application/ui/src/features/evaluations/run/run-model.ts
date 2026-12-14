import {
    SchemaEvaluation,
    SchemaEvaluationModel,
    SchemaEvaluationTrial,
    SchemaLiveTrial,
    SchemaScene,
    SchemaSessionState,
} from '../../../api/openapi-spec';
import { backendLabel, executionModeShort } from '../setup/models-card';

/**
 * Where the run is, from the server's ``live`` trial first and this page's requests in flight second:
 *
 * - ``between``: nothing runs; the next trial is prepared (its model loads, the scene is reset) until Start.
 * - ``starting``: Start was pressed; the episode and the model's control are not both acknowledged yet.
 * - ``running``: the model drives; the clock runs from the acknowledgement.
 * - ``stopping``: S, F, Esc or the time limit; the arm's hold is not acknowledged yet.
 * - ``saving``: the arm is held; the episode is being saved.
 * - ``finished``: no trial left to run.
 */
export type RunPhase =
    | { kind: 'between'; trial: SchemaEvaluationTrial }
    | { kind: 'starting'; trial: SchemaEvaluationTrial }
    | { kind: 'running'; trial: SchemaEvaluationTrial; live: SchemaLiveTrial | null }
    | { kind: 'stopping'; trial: SchemaEvaluationTrial; live: SchemaLiveTrial | null }
    | { kind: 'saving'; trial: SchemaEvaluationTrial; live: SchemaLiveTrial | null }
    | { kind: 'finished' };

export interface InFlight {
    /** The trial whose Start request has not answered. */
    starting: number | null;
    /** The trial whose S, F or Esc request has not answered (it answers on the hold). */
    stopping: number | null;
    /**
     * The attempt whose stop the arm did not confirm (``409 hold_unconfirmed``): the server puts it back to running,
     * but the model was told to stop, so it stays Stopping… here until the server moves on (or the session ends).
     */
    unheld?: { index: number; attempt: number } | null;
}

/** The next trial to run: the server's ``next_trial``, never a skipped one. */
/**
 * Whether a trial was stopped without a result: aborted (Esc), or interrupted (the session closed, or the recording
 * was lost while the model drove, ``ended_by: "recording_lost"``). It is unscored and runs again.
 */
export const isInterrupted = (trial: SchemaEvaluationTrial) => (trial.aborts ?? 0) > 0 || trial.status === 'stopped';

export const nextTrial = (evaluation: SchemaEvaluation): SchemaEvaluationTrial | null => {
    const trials = evaluation.trials ?? [];
    const next = evaluation.next_trial != null ? trials[evaluation.next_trial] : undefined;
    // The server's next trial may be an interrupted one: Prepare runs it again.
    if (next !== undefined && (next.status === 'pending' || next.status === 'stopped')) {
        return next;
    }
    return trials.find((trial) => trial.status === 'pending') ?? null;
};

export const derivePhase = (evaluation: SchemaEvaluation, inFlight: InFlight): RunPhase => {
    const trials = evaluation.trials ?? [];
    const live = evaluation.live ?? null;
    if (inFlight.stopping !== null && trials[inFlight.stopping]) {
        return { kind: 'stopping', trial: trials[inFlight.stopping], live };
    }
    const unheld = inFlight.unheld ?? null;
    if (
        unheld !== null &&
        live !== null &&
        live.index === unheld.index &&
        live.attempt === unheld.attempt &&
        (live.phase === 'running' || live.phase === 'stopping') &&
        trials[live.index]
    ) {
        return { kind: 'stopping', trial: trials[live.index], live };
    }
    if (live !== null && trials[live.index]) {
        const trial = trials[live.index];
        switch (live.phase) {
            case 'starting':
                return { kind: 'starting', trial };
            case 'running':
                return { kind: 'running', trial, live };
            case 'stopping':
                return { kind: 'stopping', trial, live };
            case 'saving':
                return { kind: 'saving', trial, live };
            case 'preparing':
                return { kind: 'between', trial };
        }
    }
    if (inFlight.starting !== null && trials[inFlight.starting]) {
        return { kind: 'starting', trial: trials[inFlight.starting] };
    }
    const running = trials.find((trial) => trial.status === 'running');
    if (running) {
        return { kind: 'running', trial: running, live: null };
    }
    const next = evaluation.status === 'finished' ? null : nextTrial(evaluation);
    return next === null ? { kind: 'finished' } : { kind: 'between', trial: next };
};

export const trialSlot = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial | null | undefined): number => {
    if (!trial) {
        return 0;
    }
    if (trial.model_slot != null && trial.model_slot >= 0 && trial.model_slot < evaluation.models.length) {
        return trial.model_slot;
    }
    return Math.max(
        0,
        evaluation.models.findIndex((model) => model.model_id === trial.model_id)
    );
};

export const trialModel = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial | null | undefined) => {
    if (!trial) {
        return undefined;
    }
    if (trial.model_slot != null && trial.model_slot >= 0 && trial.model_slot < evaluation.models.length) {
        return evaluation.models[trial.model_slot];
    }
    return evaluation.models.find((model) => model.model_id === trial.model_id);
};

/** Whether ``trial`` belongs to ``evaluation.models[slot]``. */
export const trialBelongsToSlot = (
    evaluation: SchemaEvaluation,
    trial: SchemaEvaluationTrial,
    slot: number
): boolean => trialSlot(evaluation, trial) === slot;

/** Display name for one model entry: adds execution mode suffix when the same model appears in multiple slots. */
export const modelDisplayName = (evaluation: Pick<SchemaEvaluation, 'models' | 'control'>, slot: number): string => {
    const model = evaluation.models[slot];
    if (!model) {
        return '';
    }
    const duplicates = evaluation.models.filter((other) => other.model_id === model.model_id).length > 1;
    if (!duplicates) {
        return model.name;
    }
    const mode = model.execution?.mode ?? evaluation.control?.execution?.mode ?? 'sync';
    return `${model.name} (${executionModeShort(mode)})`;
};

/** A model's slot in this evaluation: its pick order. */
export const slotOf = (evaluation: SchemaEvaluation, model_id: string) =>
    Math.max(
        0,
        evaluation.models.findIndex((model) => model.model_id === model_id)
    );

export const trialScene = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial | null | undefined) =>
    trial ? evaluation.scenes.find((scene: SchemaScene) => scene.id === trial.scene_id) : undefined;

export const sceneNumber = (evaluation: SchemaEvaluation, scene_id: string) =>
    evaluation.scenes.findIndex((scene) => scene.id === scene_id) + 1;

/** "04" for trial index 3. */
export const trialNumber = (index: number) => String(index + 1).padStart(2, '0');

const deviceLabel = (device: string) => (device === 'auto' ? 'Auto' : device);

/**
 * "pi05 SPS (s26c) · OpenVINO · GPU": the exact model, its format and the device it runs on. The device is the one
 * the model worker reported, else the one asked for; never a guess.
 */
export const readyLine = (model: SchemaEvaluationModel, state: SchemaSessionState | null) => {
    const resolved = state?.model?.model_id === model.model_id ? state.model.resolved_device : null;
    const parts = [model.name, backendLabel(model.backend), deviceLabel(resolved ?? model.device)];
    if (model.execution?.mode) {
        parts.push(executionModeShort(model.execution.mode));
    }
    return parts;
};

/** Seconds of a trial so far: from its acknowledged start. */
export const elapsedSeconds = (startedAt: string | null | undefined, now: number) =>
    startedAt ? Math.max(0, (now - Date.parse(startedAt)) / 1000) : 0;

/** The latest trial that ended with a result: the one the saved bar names. */
export const latestScored = (evaluation: SchemaEvaluation): SchemaEvaluationTrial | null =>
    (evaluation.trials ?? [])
        .filter((trial) => trial.status === 'scored')
        .toSorted((a, b) => (b.ended_at ?? '').localeCompare(a.ended_at ?? '') || b.index - a.index)[0] ?? null;

/** Whether any trial ran (scored, stopped or skipped): the panel says Resume rather than Prepare. */
export const hasRun = (evaluation: SchemaEvaluation) =>
    (evaluation.trials ?? []).some((trial) => trial.status !== 'pending' || (trial.aborts ?? 0) > 0);
