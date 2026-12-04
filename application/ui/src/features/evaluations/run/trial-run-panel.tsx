import { ReactNode, Suspense, useEffect, useRef, useState } from 'react';

import {
    ActionButton,
    Button,
    Heading,
    Keyboard,
    StatusLight,
    Text,
    toast,
    Tooltip,
    TooltipTrigger,
} from '@geti-ui/ui';
import { Checkmark, SoundOff, SoundOn } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';

import { $api } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial, SchemaTrialScore } from '../../../api/openapi-spec';
import { formatKeyCombo, getEffectiveBindings } from '../../hotkeys/key-combo';
import { useProjectId } from '../../projects/use-project';
import { failureOf, useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { errorMessage, evaluationInvalidates } from '../api';
import { useEvaluationContext } from '../evaluation-context';
import { LabelChip } from '../label-chip';
import { describeScore, TrialResult } from '../labels';
import { ScenePhoto } from '../scene-photo';
import { EditTrialButton } from '../trial-editor';
import { useEndTone } from './end-tone';
import { DONE_TOAST, SimulatedReset } from './simulated-reset';
import {
    derivePhase,
    formatClock,
    isModelLoaded,
    liveTrialOf,
    Phase,
    secondsLeft,
    trialModel,
    trialNumber,
    trialScene,
} from './trial-phase';
import { useEvaluationKeys } from './use-evaluation-keys';

import shared from '../evaluations.module.css';
import classes from './run.module.css';

const TRIAL = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}';

/** Re-renders every ``ms`` while ``active``: the countdown and elapsed load time. */
const useNow = (active: boolean, ms = 250) => {
    const [now, setNow] = useState(() => Date.now());
    useEffect(() => {
        if (!active) {
            return;
        }
        setNow(Date.now());
        const timer = window.setInterval(() => setNow(Date.now()), ms);
        return () => window.clearInterval(timer);
    }, [active, ms]);
    return now;
};

/** The scene to reset to: its reference photo, objects and prompt. */
const ResetCard = ({
    project_id,
    evaluation,
    trial,
    isResetting,
    children,
}: {
    project_id: string;
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    isResetting: boolean;
    /** How to reset the scene: the simulation's actions, or what to do with a real arm. */
    children?: ReactNode;
}) => {
    const scene = trialScene(evaluation, trial);
    return (
        <section className={classes.card} aria-label='Reset reference'>
            <div className={classes.cardTitle}>
                <span>Reset reference</span>
                <span className={classes.cardTitleDetail}>{scene?.name}</span>
            </div>
            <div className={classes.reference}>
                <div className={classes.referencePhoto}>
                    <ScenePhoto
                        project_id={project_id}
                        photo={scene?.photo ?? null}
                        alt={`Reference photo of ${scene?.name ?? 'the scene'}`}
                    />
                </div>
                <dl className={classes.referenceFacts}>
                    <dt>Objects</dt>
                    <dd>{scene?.objects?.length ? scene.objects.join(' · ') : '—'}</dd>
                </dl>
            </div>
            <p className={classes.prompt}>“{trial.prompt}”</p>
            {isResetting && (
                <div className={classes.matchHint} role='status'>
                    Match the reference photo
                </div>
            )}
            {children}
        </section>
    );
};

const ModelChip = ({ evaluation, model_id }: { evaluation: SchemaEvaluation; model_id: string }) => {
    const index = evaluation.models.findIndex((model) => model.model_id === model_id);
    return (
        <span className={clsx(classes.modelChip, classes[`model${index}`])} aria-hidden>
            {String.fromCharCode(65 + Math.max(0, index))}
        </span>
    );
};

/** Labels tapped on a trial whose request may still be in flight: shown until the evaluation reads them back. */
interface LabelDraft {
    index: number;
    ids: string[];
    seq: number;
}

/**
 * The run screen's side bar: the scene to reset to, the model's control and countdown, Success / Fail / Abort,
 * the evaluation's labels and pause. Reset → Start trial → Success or Fail → Reset. It never switches the control
 * itself: trials start, stop and end through the evaluation's endpoints, which save the episode before handing the
 * follower back.
 */
export const TrialRunPanel = ({ evaluation }: { evaluation: SchemaEvaluation }) => {
    const { project_id } = useProjectId();
    const evaluation_id = evaluation.id ?? '';
    const { state, statuses, send, retry } = useRuntimeSession();
    const { setResultsOpen, setEvaluationId, setLiveTrial } = useEvaluationContext();
    const { data: settings } = $api.useQuery('get', '/api/settings');
    const bindings = getEffectiveBindings(settings?.hotkeys.bindings);
    const tone = useEndTone();

    const [starting, setStarting] = useState<number | null>(null);
    const [saving, setSaving] = useState<{ index: number; result: TrialResult } | null>(null);
    const [saveError, setSaveError] = useState<{ index: number; body: SchemaTrialScore; message: string } | null>(null);
    const [startError, setStartError] = useState<string | null>(null);
    const [loadError, setLoadError] = useState<string | null>(null);
    const [modelLoadingSince, setModelLoadingSince] = useState<number | null>(null);
    const [loadAttempt, setLoadAttempt] = useState(0);
    const [isPaused, setIsPaused] = useState(false);
    const [pauseNext, setPauseNext] = useState(false);
    const [labelDraft, setLabelDraft] = useState<LabelDraft | null>(null);
    const labelSeq = useRef(0);
    const [lastScored, setLastScored] = useState<number | null>(null);
    const [isResettingScene, setIsResettingScene] = useState(false);

    const meta = { awaits: evaluationInvalidates(project_id, evaluation_id) };
    const startTrial = $api.useMutation('post', `${TRIAL}/start`, { meta });
    const scoreTrial = $api.useMutation('post', `${TRIAL}/result`, { meta });
    const annotateTrial = $api.useMutation('patch', TRIAL, { meta });
    const resetTrial = $api.useMutation('post', `${TRIAL}/reset`, { meta });

    const environmentFailure = failureOf(statuses, 'environment');
    const phase: Phase = derivePhase({
        evaluation,
        state,
        environmentFailure,
        starting,
        saving: saving?.index ?? null,
        saveError,
        loadError,
        modelLoadingSince,
        isPaused,
    });
    const trials = evaluation.trials ?? [];
    const trial = 'trial' in phase ? phase.trial : null;
    const model = trialModel(evaluation, trial);
    const now = useNow(phase.kind === 'running' || phase.kind === 'swap' || phase.kind === 'starting');
    const left = phase.kind === 'running' ? secondsLeft(phase.trial, evaluation.time_limit_s ?? null, now) : null;
    const shownLabelIds =
        trial === null ? [] : labelDraft?.index === trial.index ? labelDraft.ids : (trial.label_ids ?? []);

    // The schedule says what this card says of the trial on screen (Running, Saving…, Interrupted).
    const live = liveTrialOf(phase, left);
    const liveIndex = live?.index ?? null;
    const liveLabel = live?.label ?? null;
    const liveTone = live?.tone ?? null;
    useEffect(() => {
        setLiveTrial(
            liveIndex === null || liveLabel === null || liveTone === null
                ? null
                : { index: liveIndex, label: liveLabel, tone: liveTone }
        );
    }, [liveIndex, liveLabel, liveTone, setLiveTrial]);
    useEffect(() => () => setLiveTrial(null), [setLiveTrial]);

    // Load what the next trial needs while the operator resets: the evaluation's dataset, then its model.
    const latestState = useRef(state);
    latestState.current = state;
    const next = evaluation.next_trial != null ? trials[evaluation.next_trial] : undefined;
    const nextModel = trialModel(evaluation, next);
    const canPreload =
        next !== undefined &&
        nextModel !== undefined &&
        evaluation.current_trial == null &&
        evaluation.status !== 'finished' &&
        starting === null &&
        saving === null &&
        state !== null &&
        state.environment != null &&
        environmentFailure === null &&
        !state.dataset?.is_recording &&
        state.control?.type !== 'model';
    const needsDataset = state?.dataset?.dataset_id !== evaluation.dataset_id;
    const needsModel = !isModelLoaded(state, nextModel);
    const preloadKey =
        canPreload && (needsDataset || needsModel)
            ? [evaluation.dataset_id, nextModel.model_id, nextModel.backend, nextModel.device, loadAttempt].join('|')
            : null;
    const requested = useRef<string | null>(null);
    useEffect(() => {
        if (preloadKey === null) {
            requested.current = null;
            return;
        }
        if (requested.current === preloadKey || nextModel === undefined) {
            return;
        }
        requested.current = preloadKey;
        setLoadError(null);
        void (async () => {
            if (latestState.current?.dataset?.dataset_id !== evaluation.dataset_id && evaluation.dataset_id) {
                const ack = await send({ command: 'load_dataset', dataset_id: evaluation.dataset_id });
                if (!ack.ok) {
                    setLoadError(ack.error?.message ?? 'The evaluation dataset could not be opened.');
                    return;
                }
            }
            if (!isModelLoaded(latestState.current, nextModel)) {
                setModelLoadingSince(Date.now());
                const ack = await send({
                    command: 'load_model',
                    model_id: nextModel.model_id,
                    backend: nextModel.backend,
                    device: nextModel.device,
                    variant: nextModel.variant,
                });
                setModelLoadingSince(null);
                if (!ack.ok) {
                    setLoadError(ack.error?.message ?? 'The runtime could not load the model.');
                }
            }
        })();
    }, [preloadKey, nextModel, evaluation.dataset_id, send]);

    // The end tone, once per trial, when its time runs out.
    const toned = useRef<number | null>(null);
    const timedOut =
        (phase.kind === 'running' && left !== null && left <= 0) || (phase.kind === 'scoring' && phase.timedOut);
    useEffect(() => {
        if (timedOut && trial !== null && toned.current !== trial.index) {
            toned.current = trial.index;
            tone.play();
        }
    }, [timedOut, trial, tone]);

    const path = (index: number) => ({ path: { project_id, evaluation_id, index } });

    const start = async () => {
        const session_id = state?.session_id;
        if (phase.kind !== 'reset' || phase.whyNotReady !== null || session_id === undefined || isResettingScene) {
            return;
        }
        const index = phase.trial.index;
        setStarting(index);
        setStartError(null);
        try {
            await startTrial.mutateAsync({ params: path(index), body: { session_id } });
        } catch (error) {
            const message = errorMessage(error, 'The trial did not start.');
            setStartError(message);
            toast.negative(`Trial ${trialNumber(index)} did not start: ${message}`);
        } finally {
            setStarting(null);
        }
    };

    const save = async (index: number, body: SchemaTrialScore) => {
        setSaving({ index, result: body.result });
        setSaveError(null);
        try {
            await scoreTrial.mutateAsync({ params: path(index), body });
            setLastScored(index);
            if (pauseNext) {
                setIsPaused(true);
                setPauseNext(false);
            }
        } catch (error) {
            setSaveError({ index, body, message: errorMessage(error, 'The result was not saved.') });
        } finally {
            setSaving(null);
        }
    };

    /** S or F: ends model control at once (a running trial is stopped, its episode saved) and saves the result. */
    const scoreNow = (result: TrialResult) => {
        if (trial === null || !['running', 'scoring', 'saveFailed'].includes(phase.kind)) {
            return;
        }
        void save(trial.index, { result, label_ids: shownLabelIds });
    };

    /** A label chip or its key: on or off for the trial on screen, which keeps running. */
    const canLabel = phase.kind === 'running' || phase.kind === 'scoring' || phase.kind === 'saveFailed';
    const toggleLabel = async (label_id: string) => {
        if (!canLabel || trial === null) {
            return;
        }
        const index = trial.index;
        const ids = shownLabelIds.includes(label_id)
            ? shownLabelIds.filter((id) => id !== label_id)
            : [...shownLabelIds, label_id];
        const seq = ++labelSeq.current;
        setLabelDraft({ index, ids, seq });
        try {
            await annotateTrial.mutateAsync({ params: path(index), body: { label_ids: ids } });
        } catch (error) {
            toast.negative(errorMessage(error, 'The label was not saved.'));
        }
        // The evaluation was read again: it shows the labels now, unless another tap came since.
        setLabelDraft((draft) => (draft?.seq === seq ? null : draft));
    };

    const abort = async () => {
        if (phase.kind !== 'running') {
            return;
        }
        const index = phase.trial.index;
        try {
            await resetTrial.mutateAsync({ params: path(index) });
            toast.info(`Trial ${trialNumber(index)} aborted, not scored. It runs again next.`, DONE_TOAST);
        } catch (error) {
            toast.negative(errorMessage(error, 'The trial was not aborted.'));
        }
    };

    const prepareRetry = async (index: number) => {
        try {
            await resetTrial.mutateAsync({ params: path(index) });
        } catch (error) {
            toast.negative(errorMessage(error, 'The trial could not be reset.'));
        }
    };

    const canScore = phase.kind === 'running' || phase.kind === 'scoring' || phase.kind === 'saveFailed';
    const isReady = phase.kind === 'reset' && phase.whyNotReady === null && !isResettingScene;

    useEvaluationKeys({
        combos: {
            [bindings['evaluation.start_trial']]: isReady ? () => void start() : undefined,
            [bindings['evaluation.abort_trial']]: phase.kind === 'running' ? () => void abort() : undefined,
            [bindings['evaluation.score_success']]: canScore ? () => scoreNow('success') : undefined,
            [bindings['evaluation.score_fail']]: canScore ? () => scoreNow('fail') : undefined,
        },
        keys: Object.fromEntries(
            evaluation.labels.flatMap((label) =>
                label.key ? [[label.key.toLowerCase(), canLabel ? () => void toggleLabel(label.id) : undefined]] : []
            )
        ),
    });

    const last =
        lastScored !== null && trials[lastScored]?.status === 'scored'
            ? trials[lastScored]
            : trials
                  .filter((candidate) => candidate.status === 'scored')
                  .toSorted((a, b) => (b.ended_at ?? '').localeCompare(a.ended_at ?? '') || b.index - a.index)[0];

    const modelName = model?.name ?? 'the model';
    const key = (
        action:
            'evaluation.start_trial' | 'evaluation.abort_trial' | 'evaluation.score_success' | 'evaluation.score_fail'
    ) => formatKeyCombo(bindings[action]);

    const control = controlCopy(phase, { modelName, now, left, timeLimit: evaluation.time_limit_s ?? null });

    return (
        <div className={classes.panel}>
            {phase.kind === 'complete' ? (
                <section className={clsx(classes.card, classes.complete)} aria-label='Evaluation complete'>
                    <span className={classes.completeMark} aria-hidden>
                        <Checkmark />
                    </span>
                    <Heading level={3} margin={0}>
                        {evaluation.n_scored === evaluation.n_trials ? 'Evaluation complete.' : 'Evaluation ended.'}
                    </Heading>
                    <Text>
                        {evaluation.n_scored} of {evaluation.n_trials} trials saved.
                    </Text>
                    <div className={classes.completeActions}>
                        <Button variant='accent' onPress={() => setResultsOpen(true)}>
                            View results
                        </Button>
                        <Button variant='secondary' onPress={() => setEvaluationId(null)}>
                            New evaluation
                        </Button>
                    </div>
                </section>
            ) : trial !== null ? (
                <ResetCard
                    project_id={project_id}
                    evaluation={evaluation}
                    trial={trial}
                    isResetting={['reset', 'swap', 'returning', 'paused', 'loadFailed'].includes(phase.kind)}
                >
                    {state?.environment && state.session_id && (
                        <Suspense fallback={null}>
                            <SimulatedReset
                                evaluation={evaluation}
                                trial={trial}
                                robot_id={state.environment.robot_id}
                                session_id={state.session_id}
                                isHeld={state.control == null}
                                canReset={
                                    ['reset', 'swap', 'paused', 'loadFailed'].includes(phase.kind) &&
                                    trial.status === 'pending' &&
                                    starting === null
                                }
                                onResetting={setIsResettingScene}
                            />
                        </Suspense>
                    )}
                </ResetCard>
            ) : null}

            {phase.kind !== 'complete' && (
                <section className={classes.card} aria-label='Model control'>
                    <div className={classes.cardTitle}>
                        <span className={classes.controlTitle} title={model?.name}>
                            {trial && <ModelChip evaluation={evaluation} model_id={trial.model_id} />}
                            <span className={classes.truncate}>{model?.name ?? '—'}</span>
                            <span className={classes.cardTitleDetail}>· Model control</span>
                        </span>
                        <TooltipTrigger>
                            <ActionButton
                                isQuiet
                                aria-label={tone.isOn ? 'Mute the end tone' : 'Play a tone when time runs out'}
                                aria-pressed={tone.isOn}
                                onPress={tone.toggle}
                            >
                                {tone.isOn ? <SoundOn /> : <SoundOff />}
                            </ActionButton>
                            <Tooltip>{tone.isOn ? 'End tone on' : 'End tone off'}</Tooltip>
                        </TooltipTrigger>
                    </div>
                    <div key={phase.kind} className={classes.fade}>
                        <div className={classes.statusRow} role='status' aria-live='polite'>
                            <StatusLight variant={control.light}>{control.title}</StatusLight>
                            {control.clock !== null && (
                                <span className={clsx(classes.clock, left !== null && left <= 10 && classes.clockLow)}>
                                    {control.clock}
                                </span>
                            )}
                        </div>
                        {control.detail && <Text UNSAFE_className={classes.detail}>{control.detail}</Text>}
                        {phase.kind === 'scoring' && phase.trial.error && (
                            <Text UNSAFE_className={classes.warning}>{phase.trial.error}</Text>
                        )}
                        {phase.kind === 'reset' && startError !== null && (
                            <Text UNSAFE_className={classes.warning}>Did not start: {startError}</Text>
                        )}
                        <ControlActions
                            phase={phase}
                            isReady={isReady}
                            startKey={key('evaluation.start_trial')}
                            onStart={() => void start()}
                            onRetryLoad={() => setLoadAttempt((value) => value + 1)}
                            onRetrySave={() => saveError && void save(saveError.index, saveError.body)}
                            onResume={() => setIsPaused(false)}
                            onReconnect={retry}
                            onPrepareRetry={(index) => void prepareRetry(index)}
                            isStarting={phase.kind === 'starting'}
                        />
                    </div>
                </section>
            )}

            {phase.kind !== 'complete' && (
                <section className={classes.card} aria-label='End the trial'>
                    <div className={classes.cardTitle}>
                        <span>End trial</span>
                        {trial && canScore && (
                            <span className={classes.cardTitleDetail}>Trial {trialNumber(trial.index)}</span>
                        )}
                    </div>
                    <div className={classes.resultButtons} role='group' aria-label='Score the trial'>
                        {(
                            [
                                ['success', 'Success', shared.success, key('evaluation.score_success')],
                                ['fail', 'Fail', shared.failure, key('evaluation.score_fail')],
                            ] as const
                        ).map(([result, label, resultTone, hotkey]) => (
                            <button
                                key={result}
                                type='button'
                                className={clsx(
                                    classes.resultButton,
                                    resultTone,
                                    saving?.result === result && classes.selectedResult
                                )}
                                disabled={!canScore}
                                aria-keyshortcuts={hotkey}
                                onClick={(event) => {
                                    // Off the button, so a later Space cannot press it again.
                                    event.currentTarget.blur();
                                    scoreNow(result);
                                }}
                            >
                                <kbd className={classes.resultKey}>{hotkey}</kbd>
                                <span>{label}</span>
                            </button>
                        ))}
                    </div>
                    <Button
                        variant='negative'
                        isDisabled={phase.kind !== 'running'}
                        onPress={() => void abort()}
                        isPending={resetTrial.isPending}
                        UNSAFE_className={clsx(classes.noWrap, classes.abortButton)}
                    >
                        <Text>Abort · not scored</Text>
                        <Keyboard UNSAFE_className={classes.hotkey}>{key('evaluation.abort_trial')}</Keyboard>
                    </Button>
                    {evaluation.labels.length > 0 && (
                        <div className={classes.observations}>
                            <span className={classes.observationsTitle}>Labels · tap without stopping the trial</span>
                            <div className={clsx(shared.chips, classes.observationChips)}>
                                {evaluation.labels.map((label) => (
                                    <LabelChip
                                        key={label.id}
                                        label={label}
                                        isOn={canLabel && shownLabelIds.includes(label.id)}
                                        isDisabled={!canLabel}
                                        onToggle={() => void toggleLabel(label.id)}
                                    />
                                ))}
                            </div>
                        </div>
                    )}
                    {last !== undefined && (
                        <div className={classes.lastSaved}>
                            <span className={classes.lastSavedText} role='status'>
                                #{trialNumber(last.index)} saved · {describeScore(evaluation, last)}
                                {last.notes ? ' · note' : ''}
                            </span>
                            <EditTrialButton
                                evaluation={evaluation}
                                trial={last}
                                isQuiet
                                isDisabled={saving?.index === last.index}
                            />
                        </div>
                    )}
                </section>
            )}

            <div className={classes.footerActions}>
                {phase.kind === 'running' || phase.kind === 'scoring' || phase.kind === 'saving' ? (
                    <Button
                        variant='secondary'
                        onPress={() => setPauseNext(!pauseNext)}
                        aria-pressed={pauseNext}
                        UNSAFE_className={clsx(classes.noWrap, pauseNext && classes.pressed)}
                    >
                        {pauseNext ? 'Pausing after this trial' : 'Pause next'}
                    </Button>
                ) : (
                    ['reset', 'swap', 'loadFailed', 'returning'].includes(phase.kind) && (
                        <Button variant='secondary' onPress={() => setIsPaused(true)}>
                            Pause evaluation
                        </Button>
                    )
                )}
            </div>
        </div>
    );
};

interface ControlCopy {
    light: 'positive' | 'notice' | 'negative' | 'neutral' | 'info';
    title: string;
    detail: string | null;
    clock: string | null;
}

/** What the control card says in each phase. */
const controlCopy = (
    phase: Phase,
    {
        modelName,
        now,
        left,
        timeLimit,
    }: { modelName: string; now: number; left: number | null; timeLimit: number | null }
): ControlCopy => {
    switch (phase.kind) {
        case 'running':
            return left !== null && left <= 0
                ? { light: 'notice', title: 'Time limit reached', detail: 'Saving the episode…', clock: '00:00' }
                : {
                      light: 'positive',
                      title: 'Recording episode',
                      detail: null,
                      clock: left !== null ? `${formatClock(left)} left` : null,
                  };
        case 'scoring':
            return phase.timedOut
                ? {
                      light: 'notice',
                      title: 'Time limit reached.',
                      detail:
                          `Model control is off after ${Math.round(timeLimit ?? 0)} s. ` +
                          'Saving it as Fail · Timeout…',
                      clock: null,
                  }
                : { light: 'notice', title: 'Trial stopped.', detail: 'Success or Fail?', clock: null };
        case 'saving':
            return {
                light: 'notice',
                title: `Saving trial ${trialNumber(phase.trial.index)}…`,
                detail: 'The episode closes and control returns to the operator.',
                clock: null,
            };
        case 'saveFailed':
            return {
                light: 'negative',
                title: `Could not save trial ${trialNumber(phase.trial.index)}.`,
                detail: phase.message,
                clock: null,
            };
        case 'starting':
            return {
                light: 'notice',
                title: phase.loadingModel ? `Loading ${modelName}…` : 'Starting trial…',
                detail: 'Opening the episode with the scene’s prompt.',
                clock: null,
            };
        case 'interrupted':
            return {
                light: 'negative',
                title: 'Trial interrupted.',
                detail:
                    'The session closed during the trial (the connection dropped), so its episode was not saved. ' +
                    'Check the arm, then Prepare retry runs the trial again; this attempt counts as aborted.',
                clock: null,
            };
        case 'returning':
            return { light: 'notice', title: 'Returning to teleop…', detail: null, clock: null };
        case 'paused':
            return {
                light: 'neutral',
                title: 'Evaluation paused.',
                detail: 'Resume returns to reset; nothing moves.',
                clock: null,
            };
        case 'swap':
            return {
                light: 'notice',
                title: `Loading ${modelName}…`,
                detail: 'Model control is off. Reset to the reference photo.',
                clock: phase.since !== null ? formatClock((now - phase.since) / 1000) : null,
            };
        case 'loadFailed':
            return {
                light: 'negative',
                title: `Could not load ${modelName}.`,
                detail: `${phase.reason} No trial started.`,
                clock: null,
            };
        case 'disconnected':
            return {
                light: 'negative',
                title: 'Robot disconnected.',
                detail: 'Control is unknown. Check the arm before resetting.',
                clock: null,
            };
        case 'reset':
            return phase.whyNotReady === null
                ? {
                      light: 'info',
                      title: 'Ready',
                      detail: 'Model control is off until you start.',
                      clock: null,
                  }
                : { light: 'neutral', title: 'Getting ready', detail: phase.whyNotReady, clock: null };
        case 'complete':
            return { light: 'positive', title: 'Evaluation complete.', detail: null, clock: null };
    }
};

const ControlActions = ({
    phase,
    isReady,
    startKey,
    onStart,
    onRetryLoad,
    onRetrySave,
    onResume,
    onReconnect,
    onPrepareRetry,
    isStarting,
}: {
    phase: Phase;
    isReady: boolean;
    startKey: string;
    onStart: () => void;
    onRetryLoad: () => void;
    onRetrySave: () => void;
    onResume: () => void;
    onReconnect: () => void;
    onPrepareRetry: (index: number) => void;
    isStarting: boolean;
}): ReactNode => {
    switch (phase.kind) {
        case 'loadFailed':
            return (
                <Button variant='accent' onPress={onRetryLoad} UNSAFE_className={classes.bigButton}>
                    Retry load
                </Button>
            );
        case 'saveFailed':
            return (
                <Button variant='accent' onPress={onRetrySave} UNSAFE_className={classes.bigButton}>
                    Retry save
                </Button>
            );
        case 'paused':
            return (
                <Button variant='accent' onPress={onResume} UNSAFE_className={classes.bigButton}>
                    Resume
                </Button>
            );
        case 'disconnected':
            return (
                <div className={classes.actionRow}>
                    <Button variant='accent' onPress={onReconnect}>
                        Reconnect
                    </Button>
                    {phase.trial && (
                        <Button variant='secondary' onPress={() => phase.trial && onPrepareRetry(phase.trial.index)}>
                            Prepare retry
                        </Button>
                    )}
                </div>
            );
        case 'interrupted':
            return (
                <Button
                    variant='accent'
                    onPress={() => onPrepareRetry(phase.trial.index)}
                    UNSAFE_className={classes.bigButton}
                >
                    Prepare retry
                </Button>
            );
        case 'reset':
        case 'swap':
        case 'starting':
        case 'returning':
            return (
                <Button
                    variant='accent'
                    isDisabled={!isReady}
                    isPending={isStarting}
                    onPress={onStart}
                    UNSAFE_className={classes.bigButton}
                >
                    <Text>Start trial {phase.trial ? trialNumber(phase.trial.index) : ''}</Text>
                    <Keyboard UNSAFE_className={classes.hotkey}>{startKey}</Keyboard>
                </Button>
            );
        default:
            return null;
    }
};
