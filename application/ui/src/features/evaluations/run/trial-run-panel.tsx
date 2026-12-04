import { ReactNode, Suspense, useEffect, useRef, useState } from 'react';

import {
    ActionButton,
    Button,
    Content,
    Dialog,
    DialogTrigger,
    Divider,
    Heading,
    Keyboard,
    StatusLight,
    Text,
    toast,
    Tooltip,
    TooltipTrigger,
} from '@geti-ui/ui';
import { Add, Checkmark, Remove, SoundOff, SoundOn } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';

import { $api } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial, SchemaTrialOutcome } from '../../../api/openapi-spec';
import { formatKeyCombo, getEffectiveBindings } from '../../hotkeys/key-combo';
import { useProjectId } from '../../projects/use-project';
import { failureOf, useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { errorMessage, evaluationInvalidates } from '../api';
import { useEvaluationContext } from '../evaluation-context';
import { HUMAN_TOUCH_OUTCOME, outcomeButtons, outcomeLabel, TIMEOUT_OUTCOME } from '../outcomes';
import { ScenePhoto } from '../scene-photo';
import { useEndTone } from './end-tone';
import { OutcomeGrid } from './outcome-grid';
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

/** Seconds from an ISO time to now. */
const secondsSince = (iso: string) => (Date.now() - Date.parse(iso)) / 1000;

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

/** The scene to reset to: its reference photo, objects, prompt and expected box. */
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
                    <dt>Expected</dt>
                    <dd>{scene?.expected || '—'}</dd>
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

/** Grasp attempts and the release time, counted while the model drives; sent with the outcome. */
interface TrialCounts {
    index: number;
    attempts: number;
    touched: boolean;
    release: number | null;
}

/**
 * The run screen's side bar: the scene to reset to, the model's control and countdown, the six outcomes, abort
 * and pause. Reset → Start trial → Score → Reset. It never switches the control itself: trials start, stop and
 * end through the evaluation's endpoints, which save the episode before handing the follower back.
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
    const [saving, setSaving] = useState<{ index: number; outcome: string } | null>(null);
    const [saveError, setSaveError] = useState<{ index: number; body: SchemaTrialOutcome; message: string } | null>(
        null
    );
    const [startError, setStartError] = useState<string | null>(null);
    const [loadError, setLoadError] = useState<string | null>(null);
    const [modelLoadingSince, setModelLoadingSince] = useState<number | null>(null);
    const [loadAttempt, setLoadAttempt] = useState(0);
    const [isPaused, setIsPaused] = useState(false);
    const [pauseNext, setPauseNext] = useState(false);
    const [counts, setCounts] = useState<TrialCounts | null>(null);
    const [lastScored, setLastScored] = useState<number | null>(null);
    const [isResettingScene, setIsResettingScene] = useState(false);

    const meta = { awaits: evaluationInvalidates(project_id, evaluation_id) };
    const startTrial = $api.useMutation('post', `${TRIAL}/start`, { meta });
    const scoreTrial = $api.useMutation('post', `${TRIAL}/outcome`, { meta });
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
    const trialCounts = counts !== null && trial !== null && counts.index === trial.index ? counts : null;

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
        setCounts({ index, attempts: 0, touched: false, release: null });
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

    const save = async (index: number, body: SchemaTrialOutcome) => {
        setSaving({ index, outcome: body.outcome });
        setSaveError(null);
        try {
            await scoreTrial.mutateAsync({ params: path(index), body });
            setLastScored(index);
            if (pauseNext) {
                setIsPaused(true);
                setPauseNext(false);
            }
        } catch (error) {
            setSaveError({ index, body, message: errorMessage(error, 'The outcome was not saved.') });
        } finally {
            setSaving(null);
        }
    };

    const scoreNow = (outcome: string) => {
        if (trial === null || !['running', 'scoring', 'saveFailed'].includes(phase.kind)) {
            return;
        }
        void save(trial.index, {
            outcome,
            grasp_attempts: trialCounts?.touched ? trialCounts.attempts : null,
            time_to_release_s: trialCounts?.release ?? null,
            human_touch: outcome === HUMAN_TOUCH_OUTCOME,
            notes: '',
        });
    };

    const abort = async () => {
        if (phase.kind !== 'running') {
            return;
        }
        const index = phase.trial.index;
        try {
            await resetTrial.mutateAsync({ params: path(index) });
            toast.info(`Trial ${trialNumber(index)} aborted. It runs again next, unscored.`, DONE_TOAST);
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

    const markRelease = () => {
        if (phase.kind !== 'running' || !phase.trial.started_at) {
            return;
        }
        const seconds = secondsSince(phase.trial.started_at);
        setCounts((previous) => ({
            index: phase.trial.index,
            attempts: previous?.index === phase.trial.index ? previous.attempts : 0,
            touched: previous?.index === phase.trial.index ? previous.touched : false,
            release: Math.round(seconds * 10) / 10,
        }));
    };

    const canCount = phase.kind === 'running' || phase.kind === 'scoring';
    const countAttempt = (delta: number) => {
        if (!canCount || trial === null) {
            return;
        }
        setCounts((previous) => {
            const base =
                previous?.index === trial.index
                    ? previous
                    : { index: trial.index, attempts: 0, touched: false, release: null };
            return { ...base, attempts: Math.max(0, base.attempts + delta), touched: true };
        });
    };

    const canScore = phase.kind === 'running' || phase.kind === 'scoring' || phase.kind === 'saveFailed';
    const preselected = phase.kind === 'scoring' && phase.timedOut ? TIMEOUT_OUTCOME : null;
    const isReady = phase.kind === 'reset' && phase.whyNotReady === null && !isResettingScene;
    const buttons = outcomeButtons(evaluation.outcomes);

    useEvaluationKeys({
        combos: {
            [bindings['evaluation.start_trial']]: isReady ? () => void start() : undefined,
            [bindings['evaluation.abort_trial']]: phase.kind === 'running' ? () => void abort() : undefined,
            [bindings['evaluation.mark_release']]: phase.kind === 'running' ? markRelease : undefined,
        },
        keys: {
            ...Object.fromEntries(
                buttons.map((button) => [button.key, canScore ? () => scoreNow(button.name) : undefined])
            ),
            '+': canCount ? () => countAttempt(1) : undefined,
            '=': canCount ? () => countAttempt(1) : undefined,
            '-': canCount ? () => countAttempt(-1) : undefined,
            Enter: preselected !== null ? () => scoreNow(preselected) : undefined,
        },
    });

    const last =
        lastScored !== null && trials[lastScored]?.status === 'scored'
            ? trials[lastScored]
            : trials
                  .filter((candidate) => candidate.status === 'scored')
                  .toSorted((a, b) => (b.ended_at ?? '').localeCompare(a.ended_at ?? '') || b.index - a.index)[0];

    const editLast = (outcome: string) => {
        if (last === undefined) {
            return;
        }
        void save(last.index, {
            outcome,
            grasp_attempts: last.grasp_attempts ?? null,
            time_to_release_s: last.time_to_release_s ?? null,
            human_touch: outcome === HUMAN_TOUCH_OUTCOME,
            notes: last.notes,
        });
    };

    const modelName = model?.name ?? 'the model';
    const key = (action: 'evaluation.start_trial' | 'evaluation.abort_trial' | 'evaluation.mark_release') =>
        formatKeyCombo(bindings[action]);

    const lastSaved =
        last === undefined
            ? null
            : `Trial ${trialNumber(last.index)} · ` +
              (last.outcome === TIMEOUT_OUTCOME
                  ? `Timeout recorded · ${Math.round(evaluation.time_limit_s ?? 0)} s`
                  : `${outcomeLabel(last.outcome)} saved`);
    const control = controlCopy(phase, {
        modelName,
        now,
        left,
        timeLimit: evaluation.time_limit_s ?? null,
        lastSaved,
    });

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
                    {(phase.kind === 'running' || phase.kind === 'scoring') && (
                        <div className={classes.counters}>
                            <span className={classes.counterLabel}>Attempts</span>
                            <ActionButton
                                aria-label='One grasp attempt fewer'
                                aria-keyshortcuts='-'
                                onPress={() => countAttempt(-1)}
                            >
                                <Remove />
                            </ActionButton>
                            <span className={clsx(classes.counterValue, shared.tabular)} aria-live='polite'>
                                {trialCounts?.attempts ?? 0}
                            </span>
                            <ActionButton
                                aria-label='One more grasp attempt'
                                aria-keyshortcuts='+'
                                onPress={() => countAttempt(1)}
                            >
                                <Add />
                            </ActionButton>
                            <Button
                                variant='secondary'
                                isDisabled={phase.kind !== 'running'}
                                onPress={markRelease}
                                UNSAFE_className={clsx(classes.releaseButton, classes.noWrap)}
                            >
                                <Text>
                                    {trialCounts?.release != null
                                        ? `Release ${trialCounts.release.toFixed(1)} s`
                                        : 'Mark release'}
                                </Text>
                                <Keyboard UNSAFE_className={classes.hotkey}>{key('evaluation.mark_release')}</Keyboard>
                            </Button>
                        </div>
                    )}
                </section>
            )}

            {phase.kind !== 'complete' && (
                <OutcomeGrid
                    outcomes={evaluation.outcomes}
                    onScore={(outcome) => scoreNow(outcome.name)}
                    isEnabled={canScore}
                    preselected={preselected}
                    selected={saving?.outcome ?? null}
                />
            )}

            <div className={classes.footerActions}>
                {phase.kind === 'running' ? (
                    <Button
                        variant='negative'
                        onPress={() => void abort()}
                        isPending={resetTrial.isPending}
                        UNSAFE_className={classes.noWrap}
                    >
                        <Text>Abort trial</Text>
                        <Keyboard UNSAFE_className={classes.hotkey}>{key('evaluation.abort_trial')}</Keyboard>
                    </Button>
                ) : (
                    last !== undefined && (
                        <EditLastOutcome
                            trial={last}
                            evaluation={evaluation}
                            isDisabled={phase.kind === 'saving'}
                            onPick={editLast}
                        />
                    )
                )}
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
        lastSaved,
    }: { modelName: string; now: number; left: number | null; timeLimit: number | null; lastSaved: string | null }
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
                          'Timeout is suggested: press Enter or pick the outcome.',
                      clock: null,
                  }
                : { light: 'notice', title: 'Trial stopped.', detail: 'Score the trial.', clock: null };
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
                    'Check the arm, then Prepare retry runs the trial again, unscored.',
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
                      detail: lastSaved ?? 'Model control is off until you start.',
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

/** Fix a mistapped outcome without running the trial again. */
const EditLastOutcome = ({
    trial,
    evaluation,
    isDisabled,
    onPick,
}: {
    trial: SchemaEvaluationTrial;
    evaluation: SchemaEvaluation;
    isDisabled: boolean;
    onPick: (outcome: string) => void;
}) => (
    <DialogTrigger type='popover' placement='top'>
        <Button variant='secondary' isDisabled={isDisabled}>
            Edit last outcome
        </Button>
        {(close) => (
            <Dialog size='S'>
                <Heading>
                    Trial {trialNumber(trial.index)} · {trialScene(evaluation, trial)?.name}
                </Heading>
                <Divider />
                <Content>
                    <Text UNSAFE_className={classes.detail}>
                        Saved as {outcomeLabel(trial.outcome)}. Pick the outcome it should have been.
                    </Text>
                    <div className={classes.editGrid}>
                        {outcomeButtons(evaluation.outcomes).map((outcome) => (
                            <Button
                                key={outcome.name}
                                variant={outcome.name === trial.outcome ? 'accent' : 'secondary'}
                                onPress={() => {
                                    close();
                                    if (outcome.name !== trial.outcome) {
                                        onPick(outcome.name);
                                    }
                                }}
                            >
                                {outcome.label}
                            </Button>
                        ))}
                    </div>
                </Content>
            </Dialog>
        )}
    </DialogTrigger>
);
