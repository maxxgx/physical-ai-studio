import { CSSProperties, ReactNode, useEffect, useState } from 'react';

import { Button, Checkbox, Icon, ProgressCircle, Text } from '@geti-ui/ui';
import { AlertCircle, Checkmark, Close, Edit, Play, Refresh } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';

import { $api } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { useRobotSimulationLaunch } from '../../simulation/robot-simulation';
import { errorMessage } from '../api';
import { formatDuration, trialSeconds } from '../format';
import { LabelChip } from '../label-chip';
import { aggregateItems, formatItemFraction, isMultiEval, trialItemCounts, trialTargetCount } from '../multi-eval';
import { ScoreDots } from '../score-dots';
import { SlotSwatch } from '../slot-swatch';
import {
    elapsedSeconds,
    isInterrupted,
    latestScored,
    modelDisplayName,
    readyLine,
    sceneNumber,
    trialBelongsToSlot,
    trialNumber,
    trialScene,
    trialSlot,
} from './run-model';
import { RunController } from './use-run';

import classes from './run-page.module.css';

const RESET_SCENE = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/reset-scene';

/** Re-renders every ``ms`` while ``active``: the clock and how long a model has been loading. */
export const useNow = (active: boolean, ms = 250) => {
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

export type ArmPillKind = 'held' | 'leader' | 'model' | 'starting' | 'stopping' | 'ending' | 'off' | 'checking';

const PILL: Record<ArmPillKind, string> = {
    held: 'Holding position',
    leader: 'Leader in control',
    model: 'Model driving',
    starting: 'Starting…',
    stopping: 'Stopping…',
    ending: 'Ending session…',
    off: 'Arm state unknown',
    checking: 'Arm state unknown',
};

export const ArmPill = ({ kind }: { kind: ArmPillKind }) => (
    <span className={classes.pill} data-kind={kind} role='status'>
        {['starting', 'stopping', 'ending', 'checking'].includes(kind) ? (
            <ProgressCircle size='S' isIndeterminate aria-hidden UNSAFE_className={classes.pillSpin} />
        ) : (
            <span className={classes.pillDot} aria-hidden />
        )}
        {PILL[kind]}
    </span>
);

export const Clock = ({ seconds, limit }: { seconds: number; limit: number | null }) => (
    <span className={classes.clock} aria-label='Trial clock'>
        <span className={classes.clockNow}>{formatDuration(seconds)}</span>
        {limit !== null && <small> / {formatDuration(limit)}</small>}
    </span>
);

/** Which model runs, on which scene, with which prompt. */
export const Who = ({ evaluation, trial }: { evaluation: SchemaEvaluation; trial: SchemaEvaluationTrial }) => {
    const scene = trialScene(evaluation, trial);
    const number = sceneNumber(evaluation, trial.scene_id);
    const slot = trialSlot(evaluation, trial);
    const model = evaluation.models[slot];
    return (
        <div className={classes.who}>
            <div className={classes.whoModel}>
                <SlotSwatch slot={slot} color={model?.color} />
                <span>{modelDisplayName(evaluation, slot)}</span>
            </div>
            <div className={classes.whoScene}>
                Scene {number}
                {scene?.name && scene.name !== `Scene ${number}` ? ` · ${scene.name}` : ''}
            </div>
            <div className={classes.prompt}>“{trial.prompt || scene?.prompt}”</div>
        </div>
    );
};

const Key = ({ children }: { children: ReactNode }) => <kbd className={classes.kbd}>{children}</kbd>;

/** "04 saved · Success · 0:29", with Episode link, Edit [E] and Note [N] while the server lets it change. */
export const SavedBar = ({
    evaluation,
    onEdit,
    onNote,
}: {
    evaluation: SchemaEvaluation;
    onEdit: (trial: SchemaEvaluationTrial) => void;
    onNote: (trial: SchemaEvaluationTrial) => void;
}) => {
    const { project_id } = useProjectId();
    const trial = latestScored(evaluation);
    if (trial === null) {
        return null;
    }
    const timeout = evaluation.labels.find((label) => label.builtin === 'timeout');
    const seconds = trialSeconds(trial);
    const multi = isMultiEval(evaluation);
    const counts = multi ? trialItemCounts(trial, evaluation.multi_eval) : null;
    const outcomeLabel = counts
        ? `${formatItemFraction(counts.succeeded, counts.total)}${
              counts.isPartial ? ' partial' : trial.result === 'success' ? ' full' : ''
          }`
        : trial.result === 'success'
          ? 'Success'
          : 'Fail';
    const text = [
        outcomeLabel,
        timeout && (trial.label_ids ?? []).includes(timeout.id) ? 'Timeout' : null,
        seconds !== null ? formatDuration(seconds) : null,
    ]
        .filter(Boolean)
        .join(' · ');
    const episodeUrl =
        evaluation.dataset_id && trial.episode_index != null
            ? paths.project.datasets.recordingEpisode({
                  project_id,
                  dataset_id: evaluation.dataset_id,
                  episode_index: String(trial.episode_index),
              })
            : null;
    return (
        <div className={classes.saved} data-testid='saved-bar'>
            <span
                className={clsx(
                    classes.mark,
                    trial.result === 'success' ? classes.ok : counts?.isPartial ? classes.partial : classes.fail
                )}
                aria-hidden
            >
                {trial.result === 'success' ? <Checkmark /> : counts?.isPartial ? '◐' : <Close />}
            </span>
            <span>
                <b>{trialNumber(trial.index)}</b> saved · {text}
            </span>
            <span className={classes.spacer} />
            {episodeUrl && (
                <a
                    href={episodeUrl}
                    target='_blank'
                    rel='noreferrer'
                    className={classes.linkButton}
                    title='Open episode in dataset viewer (new tab)'
                >
                    Ep {trial.episode_index! + 1} ↗
                </a>
            )}
            {trial.editable && (
                <>
                    <button type='button' className={classes.linkButton} onClick={() => onEdit(trial)}>
                        <Edit width={14} height={14} aria-hidden />
                        Edit
                        <Key>E</Key>
                    </button>
                    <button
                        type='button'
                        className={classes.linkButton}
                        aria-label='Note'
                        onClick={() => onNote(trial)}
                    >
                        Note
                        <Key>N</Key>
                    </button>
                </>
            )}
        </div>
    );
};

const Step = ({
    state,
    children,
    actions,
    testId,
}: {
    state: 'ok' | 'run' | 'bad' | 'todo';
    children: ReactNode;
    actions?: ReactNode;
    testId?: string;
}) => (
    <div className={classes.step} data-state={state} data-testid={testId}>
        <span className={classes.stepIcon} aria-hidden>
            {state === 'ok' ? (
                <Checkmark />
            ) : state === 'run' ? (
                <ProgressCircle size='S' isIndeterminate aria-label='Working' />
            ) : state === 'bad' ? (
                <AlertCircle />
            ) : (
                '○'
            )}
        </span>
        <span className={classes.stepText}>{children}</span>
        {actions && <span className={classes.stepActions}>{actions}</span>}
    </div>
);

/** Start was refused for want of a fresh robot reading: Reconnect, then Start may try again. */
const StaleStep = ({ run }: { run: RunController }) => {
    const { send } = useRuntimeSession();
    return (
        <Step
            state='bad'
            testId='follower-stale'
            actions={
                <Button
                    variant='secondary'
                    onPress={() => {
                        void send({ command: 'reload_environment' });
                        run.clearFollowerStale();
                    }}
                >
                    <Icon>
                        <Refresh />
                    </Icon>
                    <Text>Reconnect</Text>
                </Button>
            }
        >
            No fresh robot reading
        </Step>
    );
};

/** The model step: loading the exact model, why it could not load, or the Ready line. */
const ModelStep = ({ run }: { run: RunController }) => {
    const { state } = useRuntimeSession();
    const now = useNow(run.modelLoad.status === 'loading', 1000);
    const model = run.model;
    if (model === undefined) {
        return null;
    }
    const [name, format, device] = readyLine(model, state);
    const detail = `${format} · ${device}`;
    switch (run.modelLoad.status) {
        case 'ready':
            return (
                <Step state='ok' testId='ready-line'>
                    <span>
                        <b>{name}</b> <span className={classes.dim}>· {detail}</span>
                    </span>
                </Step>
            );
        case 'failed':
            return (
                <Step
                    state='bad'
                    testId='load-failed'
                    actions={
                        <>
                            <Button variant='secondary' onPress={run.retryLoad}>
                                <Icon>
                                    <Refresh />
                                </Icon>
                                <Text>Retry</Text>
                            </Button>
                            <Button variant='secondary' isQuiet onPress={() => void run.skipModel(model.model_id)}>
                                Skip its trials
                            </Button>
                        </>
                    }
                >
                    Couldn&apos;t load <b>{name}</b>
                    <span className={classes.sub}>{`${detail} · ${run.modelLoad.message}`}</span>
                </Step>
            );
        default:
            return (
                <Step
                    state='run'
                    testId='loading-model'
                    actions={
                        run.modelLoad.status === 'loading' && run.modelLoad.since !== null ? (
                            <span className={classes.dim}>{formatDuration((now - run.modelLoad.since) / 1000)}</span>
                        ) : undefined
                    }
                >
                    Loading <b>{name}</b>
                    <span className={classes.sub}>{detail}</span>
                </Step>
            );
    }
};

/** A simulated scene resets from here; a real one is the operator's word that it matches the photo [R]. */
/** Whether the session's follower is simulated: its scene resets from here, and it has no real-arm steps. */
export const useIsSimulatedRobot = () => {
    const { project_id } = useProjectId();
    const { state } = useRuntimeSession();
    const { data: robot } = $api.useQuery(
        'get',
        '/api/projects/{project_id}/robots/{robot_id}',
        { params: { path: { project_id, robot_id: state?.environment?.robot_id ?? '' } } },
        { enabled: !!state?.environment?.robot_id }
    );
    return { isSimulated: useRobotSimulationLaunch(robot?.type ?? '') !== null, isKnown: robot !== undefined };
};

const SceneStep = ({ evaluation, run }: { evaluation: SchemaEvaluation; run: RunController }) => {
    const { project_id } = useProjectId();
    const { state } = useRuntimeSession();
    const trial = run.trial;
    const { isSimulated } = useIsSimulatedRobot();
    const reset = $api.useMutation('post', RESET_SCENE);
    // Why the last reset of this attempt failed, said on the step itself (no toast).
    const [resetError, setResetError] = useState<{ trial: string; message: string } | null>(null);
    const trialKey = trial ? `${trial.index}:${trial.attempt ?? 0}` : '';
    const failed = resetError !== null && resetError.trial === trialKey ? resetError.message : null;
    if (trial === null) {
        return null;
    }
    const scene = trialScene(evaluation, trial);
    const number = sceneNumber(evaluation, trial.scene_id);

    if (isSimulated && state?.session_id) {
        const hasPose = scene?.start?.joints != null && Object.keys(scene.start.joints).length > 0;
        return (
            <Step
                state={reset.isPending ? 'run' : run.sceneReady ? 'ok' : failed ? 'bad' : 'todo'}
                testId='scene-step'
                actions={
                    run.sceneReady || reset.isPending ? undefined : (
                        <Button
                            variant='secondary'
                            onPress={() =>
                                reset
                                    .mutateAsync({
                                        params: {
                                            path: {
                                                project_id,
                                                evaluation_id: evaluation.id ?? '',
                                                index: trial.index,
                                            },
                                        },
                                        body: { session_id: state.session_id, arm: hasPose, objects: true },
                                    })
                                    .then(() => {
                                        setResetError(null);
                                        run.setSceneReady(true);
                                    })
                                    .catch((error: unknown) =>
                                        setResetError({
                                            trial: trialKey,
                                            message: errorMessage(error, 'The scene did not reset'),
                                        })
                                    )
                            }
                        >
                            <Icon>
                                <Refresh />
                            </Icon>
                            <Text>Reset</Text>
                        </Button>
                    )
                }
            >
                {reset.isPending
                    ? `Resetting scene ${number}`
                    : `Scene ${number} ${run.sceneReady ? 'reset' : 'not reset'}`}
                {failed && !reset.isPending && (
                    <span className={classes.sub} role='alert'>
                        {failed}
                    </span>
                )}
            </Step>
        );
    }
    return (
        <div className={classes.check} data-testid='scene-step'>
            <Checkbox isSelected={run.sceneReady} onChange={run.setSceneReady}>
                {scene?.photo ? `Scene ${number} matches photo` : `Scene ${number} set up`}
            </Checkbox>
            <Key>R</Key>
        </div>
    );
};

/** Start may go: the exact model is loaded, the scene is ready, and (a real arm) its readings let it. */
export const isReadyToStart = (run: RunController, armReady: boolean) =>
    run.phase.kind === 'between' &&
    run.modelLoad.status === 'ready' &&
    run.sceneReady &&
    armReady &&
    !run.followerStale &&
    !run.mustEndSession;

export interface PanelProps {
    evaluation: SchemaEvaluation;
    run: RunController;
    /** The arm's state between trials (the real-arm card adds the leader). */
    restPill: ArmPillKind;
    /** Real arm: the steps between the model and the scene (match the leader, move to start pose). */
    armSteps?: ReactNode;
    /** Whether the real arm lets Start go (readings fresh, the arm held or led). */
    armReady: boolean;
    /** Results or the photo cover the cameras: Start's first press only uncovers. */
    isCovered: boolean;
    onUncover: () => void;
    onEdit: (trial: SchemaEvaluationTrial) => void;
    onNote: (trial: SchemaEvaluationTrial) => void;
    /** Under Start: how far from the start pose the trial will start (it warns, it doesn't gate). */
    startNote?: string | null;
    /** Custom Start handler (e.g. auto-move real arm to start pose before starting). Defaults to ``run.startTrial``. */
    onStartTrial?: () => void;
    /** Escape hatch when auto-reset is pending: start from current pose without moving first. */
    onStartFromCurrentPose?: () => void;
    /** Whether Start will auto-move the arm to start pose before starting. */
    willMoveToStart?: boolean;
    /** Whether the arm is currently auto-moving to start pose as part of starting a trial. */
    isMovingToStart?: boolean;
    /** Cancel an in-progress auto-move before the trial starts. */
    onCancelMoveToStart?: () => void;
    /** Shown while stopping (still stopping, ending the session, leaving once held). */
    stoppingBanner?: ReactNode;
    /** End session… (a Start left its episode open: only ending the session clears it). */
    onEndSession?: () => void;
    /** The run again path, for a finished run. */
    onRunAgain: () => void;
}

const ScoreButtons = ({ run, busy }: { run: RunController; busy: boolean }) => (
    <div className={classes.score}>
        <button
            type='button'
            className={clsx(classes.scoreButton, classes.ok)}
            disabled={busy}
            onClick={(event) => {
                event.currentTarget.blur();
                void run.scoreTrial('success');
            }}
        >
            <Checkmark aria-hidden />
            Success
            <Key>S</Key>
        </button>
        <button
            type='button'
            className={clsx(classes.scoreButton, classes.fail)}
            disabled={busy}
            onClick={(event) => {
                event.currentTarget.blur();
                void run.scoreTrial('fail');
            }}
        >
            <Close aria-hidden />
            Fail
            <Key>F</Key>
        </button>
    </div>
);

const MultiTallyCard = ({
    evaluation,
    trial,
    run,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    run: RunController;
}) => {
    const items = run.liveItemOutcomes;
    const target = trialTargetCount(evaluation.multi_eval, trial.scene_id);
    const okCount = items.filter((o) => o === 'success').length;
    const failCount = items.length - okCount;
    const total = target ?? items.length;
    const pct = target !== null ? Math.min(100, Math.round((100 * items.length) / target)) : 0;
    const dotsCount = target !== null && target <= 16 ? target : Math.min(items.length, 16);

    return (
        <div className={classes.multiTally} data-testid='multi-tally-card'>
            <div className={classes.multiTallyHead}>
                <span className={classes.multiTallyCount}>
                    <b>{okCount}</b>
                    {target !== null ? ` / ${target} ok` : ` ok · ${failCount} fail`}
                </span>
                <span className={classes.multiTallySub}>
                    {target !== null
                        ? `${items.length}/${target} logged${failCount > 0 ? ` · ${failCount} fail` : ''}`
                        : total > 0
                          ? `${Math.round((100 * okCount) / total)}%`
                          : 'Tap +1 OK / +1 Fail as robot works'}
                </span>
            </div>
            {dotsCount > 0 && (
                <div className={classes.multiDots} aria-hidden>
                    {Array.from({ length: dotsCount }, (_, i) => {
                        const outcome = items[i];
                        return (
                            <span
                                key={i}
                                className={clsx(
                                    classes.multiDot,
                                    outcome === 'success'
                                        ? classes.multiDotOk
                                        : outcome === 'fail'
                                          ? classes.multiDotFail
                                          : classes.multiDotTodo
                                )}
                            />
                        );
                    })}
                    {items.length > 16 && <span className={classes.multiTallySub}>{`+${items.length - 16}`}</span>}
                </div>
            )}
            {target !== null && (
                <div className={classes.multiProgress} aria-hidden>
                    <i style={{ width: `${pct}%` }} />
                </div>
            )}
        </div>
    );
};

const MultiScoreButtons = ({
    evaluation,
    trial,
    run,
    busy,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    run: RunController;
    busy: boolean;
}) => {
    const items = run.liveItemOutcomes;
    const target = trialTargetCount(evaluation.multi_eval, trial.scene_id);
    const okCount = items.filter((o) => o === 'success').length;
    const denom = target ?? items.length;
    return (
        <>
            <div className={classes.score}>
                <button
                    type='button'
                    className={clsx(classes.scoreButton, classes.ok)}
                    disabled={busy}
                    onClick={(event) => {
                        event.currentTarget.blur();
                        run.tallyItem('success');
                    }}
                >
                    <Checkmark aria-hidden />
                    +1 Success
                    <Key>S</Key>
                </button>
                <button
                    type='button'
                    className={clsx(classes.scoreButton, classes.fail)}
                    disabled={busy}
                    onClick={(event) => {
                        event.currentTarget.blur();
                        run.tallyItem('fail');
                    }}
                >
                    <Close aria-hidden />
                    +1 Fail
                    <Key>F</Key>
                </button>
            </div>
            <div className={classes.multiActions}>
                <button
                    type='button'
                    className={classes.undoBtn}
                    disabled={busy || items.length === 0}
                    onClick={(event) => {
                        event.currentTarget.blur();
                        run.undoItem();
                    }}
                >
                    ↩ Undo
                </button>
                <button
                    type='button'
                    className={classes.finishTrialBtn}
                    disabled={busy}
                    onClick={(event) => {
                        event.currentTarget.blur();
                        void run.finishMultiTrial();
                    }}
                >
                    {`Finish trial (${okCount}/${denom})`}
                </button>
            </div>
        </>
    );
};

const StopButton = ({ run, busy, label }: { run: RunController; busy: boolean; label?: string }) =>
    busy ? (
        <button type='button' className={clsx(classes.stop, classes.busy)} aria-busy disabled>
            <ProgressCircle size='S' isIndeterminate aria-hidden />
            {label ?? 'Stopping…'}
        </button>
    ) : (
        <button type='button' className={classes.stop} onClick={() => void run.abortTrial()}>
            <span className={classes.stopSquare} aria-hidden />
            Stop trial
            <Key>Esc</Key>
        </button>
    );

const VIBE_LEVELS: { score: number; label: string; color: string }[] = [
    { score: 1, label: '1 · Rough', color: '#e34850' },
    { score: 2, label: '2 · Hesitant', color: '#e68619' },
    { score: 3, label: '3 · Okay', color: '#d8b400' },
    { score: 4, label: '4 · Good', color: '#378ef0' },
    { score: 5, label: '5 · Smooth', color: '#26ab66' },
];

const VibePicker = ({ trial, run }: { trial: SchemaEvaluationTrial; run: RunController }) => {
    const current = trial.vibe_score ?? null;
    const currentMeta = VIBE_LEVELS.find((v) => v.score === current);
    return (
        <div className={classes.vibeBox} role='group' aria-label='Vibe score'>
            <div className={classes.vibeHead}>
                <span>Vibe score</span>
                <span>{currentMeta ? currentMeta.label : 'Optional (1–5)'}</span>
            </div>
            <div className={classes.vibeRow}>
                {VIBE_LEVELS.map(({ score, color }) => (
                    <button
                        key={score}
                        type='button'
                        className={classes.vibeBtn}
                        style={{ '--vibe-tone': color } as CSSProperties}
                        aria-pressed={current === score}
                        onClick={(event) => {
                            event.currentTarget.blur();
                            run.setVibeScore(current === score ? null : score);
                        }}
                    >
                        {score}
                    </button>
                ))}
            </div>
        </div>
    );
};

const Labels = ({
    evaluation,
    trial,
    run,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    run: RunController;
}) => {
    const labels = evaluation.labels.filter((label) => label.builtin !== 'timeout');
    if (labels.length === 0) {
        return null;
    }
    const on = new Set(trial.label_ids ?? []);
    return (
        <div className={classes.labels} role='group' aria-label='Labels'>
            <span className={classes.cap}>Labels</span>
            {labels.map((label) => (
                <LabelChip
                    key={label.id}
                    label={label}
                    isOn={on.has(label.id)}
                    onToggle={() => run.toggleLabel(label.id, !on.has(label.id))}
                />
            ))}
        </div>
    );
};

/** The finished run: each model's score in pick order, the last result, Open results and Run again. */
const finishedParts = (project_id: string, evaluation: SchemaEvaluation, panel: PanelProps) => {
    const trials = evaluation.trials ?? [];
    const scored = trials.filter((trial) => trial.status === 'scored').length;
    return {
        top: (
            <>
                <ArmPill kind={panel.restPill} />
                <h2 className={classes.title}>
                    {scored === trials.length
                        ? `All ${trials.length} trials scored`
                        : `${scored} of ${trials.length} scored`}
                </h2>
            </>
        ),
        mid: (
            <>
                {evaluation.models.map((model, slot) => {
                    const own = trials.filter((trial) => trialBelongsToSlot(evaluation, trial, slot));
                    const done = own.filter((trial) => trial.status === 'scored');
                    const planned = own.filter((trial) => trial.status !== 'skipped').length;
                    const itemAgg = isMultiEval(evaluation) ? aggregateItems(own, evaluation.multi_eval) : null;
                    return (
                        <div key={`${model.model_id}-${slot}`} className={classes.modelScore}>
                            <SlotSwatch slot={slot} color={model.color} />
                            <b>{modelDisplayName(evaluation, slot)}</b>
                            <span className={classes.spacer} />
                            {itemAgg !== null ? (
                                <span className={classes.multiModelSummary}>
                                    <b>{`${itemAgg.succeeded}/${itemAgg.total} items`}</b>
                                    <span className={classes.dim}>
                                        {` (${done.filter((t) => t.result === 'success').length}/${done.length} full)`}
                                    </span>
                                </span>
                            ) : (
                                <ScoreDots
                                    successes={done.filter((trial) => trial.result === 'success').length}
                                    n={done.length}
                                    planned={planned}
                                    isFinished={done.length >= planned}
                                />
                            )}
                        </div>
                    );
                })}
                <SavedBar evaluation={evaluation} onEdit={panel.onEdit} onNote={panel.onNote} />
                {panel.stoppingBanner}
            </>
        ),
        bottom: (
            <>
                <Button
                    variant='accent'
                    href={paths.project.evaluations.show({ project_id, evaluation_id: evaluation.id ?? '' })}
                    UNSAFE_className={classes.big}
                >
                    Open results
                </Button>
                <Button variant='secondary' onPress={panel.onRunAgain}>
                    <Icon>
                        <Refresh />
                    </Icon>
                    <Text>Clone &amp; edit</Text>
                </Button>
            </>
        ),
    };
};

/** The operator panel: arm pill and clock on top, a scrolling middle, and the pinned Start, or Success / Fail
 * and Stop. */
export const RunPanel = (panel: PanelProps) => {
    const { evaluation, run } = panel;
    const { project_id } = useProjectId();
    const { phase, trial } = run;
    const now = useNow(phase.kind === 'running' || phase.kind === 'stopping');
    const limit = evaluation.time_limit_s ?? null;
    const seconds = elapsedSeconds(run.startedAt, now);
    const live = 'live' in phase ? phase.live : null;
    const timesUp = live?.stop_reason === 'time_limit';
    let parts: { top: ReactNode; mid: ReactNode; bottom: ReactNode };

    if (phase.kind === 'finished') {
        parts = finishedParts(project_id, evaluation, panel);
    } else if (phase.kind === 'between' && trial !== null) {
        const resume = (evaluation.trials ?? []).some(
            (other) => other.status !== 'pending' && other.status !== 'skipped'
        );
        const saved = latestScored(evaluation);
        const ready = isReadyToStart(run, panel.armReady);
        parts = {
            top: (
                <>
                    <ArmPill kind={panel.restPill} />
                    <SavedBar evaluation={evaluation} onEdit={panel.onEdit} onNote={panel.onNote} />
                    <h2 className={classes.title}>
                        {saved !== null ? 'Next: trial' : resume ? 'Resume at trial' : 'Prepare trial'}{' '}
                        {trialNumber(trial.index)}
                    </h2>
                </>
            ),
            mid: (
                <>
                    {panel.stoppingBanner}
                    <Who evaluation={evaluation} trial={trial} />
                    <hr className={classes.rule} />
                    {/* While the session ends, nothing loads or resets: no step (a failed load included) shows. */}
                    {panel.restPill !== 'ending' && (
                        <div className={classes.steps}>
                            {run.followerStale && <StaleStep run={run} />}
                            <ModelStep run={run} />
                            {panel.armSteps}
                            <SceneStep evaluation={evaluation} run={run} />
                        </div>
                    )}
                    {isInterrupted(trial) && (
                        <div className={classes.banner} data-tone='info'>
                            Stopped once · not scored
                        </div>
                    )}
                    {run.startError !== null && (
                        <div className={classes.banner} data-tone='bad' role='alert'>
                            <span className={classes.bannerText}>Didn&apos;t start · {run.startError}</span>
                            {run.mustEndSession && panel.onEndSession && (
                                <Button variant='negative' onPress={panel.onEndSession}>
                                    End session…
                                </Button>
                            )}
                        </div>
                    )}
                </>
            ),
            bottom: panel.isMovingToStart ? (
                <button type='button' className={classes.stop} onClick={() => panel.onCancelMoveToStart?.()}>
                    <span className={classes.stopSquare} aria-hidden />
                    Cancel move &amp; hold
                    <Key>Esc</Key>
                </button>
            ) : panel.isCovered && ready ? (
                <button type='button' className={classes.start} onClick={panel.onUncover}>
                    Back to live cameras
                    <Key>Space</Key>
                </button>
            ) : (
                <button
                    type='button'
                    className={classes.start}
                    disabled={!ready || run.isWaitingForSave}
                    aria-busy={run.isWaitingForSave || undefined}
                    onClick={(event) => {
                        event.currentTarget.blur();
                        if (panel.onStartTrial) {
                            panel.onStartTrial();
                        } else {
                            void run.startTrial();
                        }
                    }}
                >
                    {run.isWaitingForSave ? (
                        <ProgressCircle size='S' isIndeterminate aria-hidden />
                    ) : (
                        <Play aria-hidden />
                    )}
                    {panel.willMoveToStart
                        ? `Move & start trial ${trialNumber(trial.index)}`
                        : `Start trial ${trialNumber(trial.index)}`}
                    <Key>Space</Key>
                </button>
            ),
        };
        if (ready && !panel.isCovered && !panel.isMovingToStart) {
            if (panel.startNote || panel.onStartFromCurrentPose) {
                parts.bottom = (
                    <>
                        {parts.bottom}
                        {panel.startNote && (
                            <span className={classes.startWarn} data-testid='start-note'>
                                {panel.startNote}
                            </span>
                        )}
                        {panel.willMoveToStart && panel.onStartFromCurrentPose && (
                            <button
                                type='button'
                                className={classes.skipResetLink}
                                onClick={panel.onStartFromCurrentPose}
                            >
                                Start from current pose (skip reset)
                            </button>
                        )}
                    </>
                );
            }
        }
    } else if (trial !== null) {
        const busy = phase.kind !== 'running';
        const override: ArmPillKind | null = ['checking', 'off', 'ending'].includes(panel.restPill)
            ? panel.restPill
            : null;
        const pill: ArmPillKind =
            override ??
            (phase.kind === 'starting'
                ? 'starting'
                : phase.kind === 'running'
                  ? 'model'
                  : phase.kind === 'saving'
                    ? panel.restPill
                    : panel.restPill === 'ending'
                      ? 'ending'
                      : 'stopping');
        parts =
            phase.kind === 'saving'
                ? {
                      top: <ArmPill kind={pill} />,
                      mid: (
                          <div className={classes.banner} data-tone='info'>
                              <ProgressCircle size='S' isIndeterminate aria-hidden />
                              Saving trial {trialNumber(trial.index)}
                              {trial.result ? ` · ${trial.result === 'success' ? 'Success' : 'Fail'}` : ''}
                          </div>
                      ),
                      bottom: (
                          <button type='button' className={classes.start} disabled>
                              <Play aria-hidden />
                              Start trial
                              <Key>Space</Key>
                          </button>
                      ),
                  }
                : {
                      top: (
                          <>
                              <div className={classes.topRow}>
                                  <ArmPill kind={pill} />
                                  <Clock seconds={phase.kind === 'starting' ? 0 : seconds} limit={limit} />
                              </div>
                              <div className={classes.bar} aria-hidden>
                                  <i style={{ width: `${limit ? Math.min(100, (100 * seconds) / limit) : 0}%` }} />
                              </div>
                          </>
                      ),
                      mid: (
                          <>
                              {timesUp && (
                                  <div className={classes.banner} data-tone='warn'>
                                      Time&apos;s up · trial {trialNumber(trial.index)}
                                  </div>
                              )}
                              {phase.kind === 'stopping' && panel.stoppingBanner}
                              <h3 className={classes.subtitle}>Trial {trialNumber(trial.index)}</h3>
                              <Who evaluation={evaluation} trial={trial} />
                              {isMultiEval(evaluation) && (
                                  <MultiTallyCard evaluation={evaluation} trial={trial} run={run} />
                              )}
                              <div className={classes.pushDown}>
                                  <VibePicker trial={trial} run={run} />
                                  <Labels evaluation={evaluation} trial={trial} run={run} />
                              </div>
                          </>
                      ),
                      bottom: (
                          <>
                              {isMultiEval(evaluation) ? (
                                  <MultiScoreButtons evaluation={evaluation} trial={trial} run={run} busy={busy} />
                              ) : (
                                  <ScoreButtons run={run} busy={busy} />
                              )}
                              <StopButton
                                  run={run}
                                  busy={phase.kind === 'stopping'}
                                  label={panel.restPill === 'ending' ? 'Ending session…' : undefined}
                              />
                          </>
                      ),
                  };
    } else {
        parts = { top: null, mid: null, bottom: null };
    }

    return (
        <aside className={classes.panel} aria-label='Trial'>
            <div className={classes.panelTop}>{parts.top}</div>
            <div className={classes.panelMid}>{parts.mid}</div>
            <div className={classes.panelBottom}>{parts.bottom}</div>
        </aside>
    );
};
