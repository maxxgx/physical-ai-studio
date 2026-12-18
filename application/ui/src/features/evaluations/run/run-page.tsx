import { CSSProperties, useEffect, useRef, useState } from 'react';

import {
    ActionButton,
    AlertDialog,
    Button,
    DialogContainer,
    Icon,
    Item,
    Loading,
    Menu,
    MenuTrigger,
    Text,
} from '@geti-ui/ui';
import { Checkmark, Close, Image, List, MoreMenu } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';
import { useNavigate } from 'react-router';

import { $api } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial, SchemaSessionCamera } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { AlignmentControls, CameraAlignment } from '../../camera-alignment';
import { useProjectId } from '../../projects/use-project';
import { CameraCell } from '../../runtime-session/cells/camera-cell';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { errorMessage, scenePhotoUrl, useEvaluation } from '../api';
import { evaluationWhen, formatDuration, formatWhen, trialSeconds } from '../format';
import { EvaluationNotFound } from '../list/evaluations-layout';
import { aggregateItems, formatItemFraction, isMultiEval, trialItemCounts } from '../multi-eval';
import { cameraPhoto, frameReference, sceneCameras, useSceneAlignment } from '../scene-camera';
import { ScoreDots } from '../score-dots';
import { SetupLocationState } from '../setup/setup-page';
import { slotClass, slotStyle, SlotSwatch } from '../slot-swatch';
import { TrialEditorDialog } from '../trial-editor';
import { newEvaluationUrl } from '../urls';
import { isNotFound, useEvaluationId } from '../use-evaluation-id';
import { useWorkspaceRobot, WorkspaceHeader } from '../workspace/evaluate-workspace';
import { ArmSteps, poseOffsets, TAKEOVER_MAX_DEG, takeoverJump, useArmReadings, WITHIN_DEG } from './arm-card';
import {
    latestScored,
    modelDisplayName,
    RunPhase,
    sceneNumber,
    trialBelongsToSlot,
    trialModel,
    trialNumber,
    trialScene,
    trialSlot,
} from './run-model';
import { ArmPillKind, isReadyToStart, RunPanel, useIsSimulatedRobot } from './run-panel';
import { TakeoverDialog } from './takeover-dialog';
import { LeaveController, useLeave } from './use-leave';
import { RunController, useRun } from './use-run';
import { useRunKeys } from './use-run-keys';

import classes from './run-page.module.css';

/** What Take over now… warns of: the largest jump when the positions compare, else that it is not known. */
/** Manual takeover refusals that mean: confirm again, on what the readings say now. */
const ASK_AGAIN = new Set(['takeover_bound_exceeded', 'readings_stale', 'environment_mismatch']);

const RUN_AGAIN = '/api/projects/{project_id}/evaluations/{evaluation_id}/run-again';
const RESET_TO_DRAFT = '/api/projects/{project_id}/evaluations/{evaluation_id}/reset-to-draft';
const RESET_SCENE = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/reset-scene';

/** While the model drives or a start, stop or save is unresolved, the page is guarded: no Results, no ⋮ exits. */
export const isGuarded = (phase: RunPhase) => phase.kind !== 'between' && phase.kind !== 'finished';

/** The trial on screen: the current one, else the latest. */
const stageTrial = (evaluation: SchemaEvaluation, run: RunController) =>
    run.trial ?? (evaluation.trials ?? []).at(-1) ?? null;

/**
 * The camera the scene's photo was taken with, large at 4:3, the other cameras and the photo stacked beside it. Every
 * live camera shows its own frame of the scene photo over it (edges by default, shared mode/opacity/guides), with an
 * Align trigger inside each tile's dark name chip; C (Compare) hides and shows them all.
 */
const Stage = ({
    evaluation,
    run,
    alignment,
}: {
    evaluation: SchemaEvaluation;
    run: RunController;
    /** Shared alignment settings and visibility (C) across every live camera on the stage. */
    alignment: CameraAlignment;
}) => {
    const { project_id } = useProjectId();
    const { state } = useRuntimeSession();
    const cameras = state?.environment?.cameras ?? [];
    const trial = stageTrial(evaluation, run);
    const scene = trialScene(evaluation, trial);
    const number = trial ? sceneNumber(evaluation, trial.scene_id) : 0;
    const { main, others } = sceneCameras(cameras, scene?.photo_camera);
    const isRecording = state?.dataset?.is_recording === true;
    const { settings, visible } = alignment;

    const feed = (item: SchemaSessionCamera, isMain: boolean) => {
        const displayName = item.name || item.key;
        const frame = cameraPhoto(scene, item.key, isMain);
        const reference = frameReference(project_id, frame, `Scene ${number} · ${displayName}`, visible, settings);
        return (
            <>
                <CameraCell camera_id={item.camera_id} reference={reference} />
                <span className={classes.camName}>
                    <span className={classes.camDot} aria-hidden />
                    <span>{displayName}</span>
                    {reference && (
                        <>
                            <span className={classes.camSep} aria-hidden>
                                ·
                            </span>
                            <AlignmentControls
                                projectId={project_id}
                                camera={displayName}
                                cameraKey={item.key}
                                alignment={alignment}
                                reference={reference}
                                placement='top start'
                                trigger={
                                    <ActionButton
                                        isQuiet
                                        UNSAFE_className={classes.camAlign}
                                        data-active={visible}
                                        aria-label={`Align ${displayName}`}
                                    >
                                        <Text>Align ▾</Text>
                                    </ActionButton>
                                }
                            />
                        </>
                    )}
                </span>
            </>
        );
    };

    return (
        <div className={classes.stage} style={{ '--side-tiles': others.length + 1 } as CSSProperties}>
            <div className={clsx(classes.camera, classes.main)} data-testid='stage-main'>
                {main ? feed(main, true) : <span className={classes.noFeed}>No camera</span>}
                {isRecording && (
                    <span className={classes.rec} data-testid='recording'>
                        <b aria-hidden />
                        Recording
                    </span>
                )}
            </div>
            <div className={classes.side}>
                {others.map((item) => (
                    <div className={classes.camera} key={item.camera_id} data-testid={`camera-tile-${item.key}`}>
                        {feed(item, false)}
                    </div>
                ))}
                <div className={classes.camera} data-testid='scene-photo-tile'>
                    {scene?.photo ? (
                        <>
                            <img src={scenePhotoUrl(project_id, scene.photo)} alt={`Scene ${number}`} />
                            <span className={classes.camName}>Scene {number} photo</span>
                        </>
                    ) : (
                        <span className={classes.noPhoto}>
                            <Image aria-hidden />
                            No photo for scene {number}
                        </span>
                    )}
                </div>
            </div>
        </div>
    );
};

const QueueTile = ({
    evaluation,
    trial,
    isCurrent,
    phase,
    onEdit,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    isCurrent: boolean;
    phase: RunPhase;
    onEdit?: (trial: SchemaEvaluationTrial) => void;
}) => {
    const model = trialModel(evaluation, trial);
    const timeout = evaluation.labels.find((label) => label.builtin === 'timeout');
    const seconds = trialSeconds(trial);
    const canEdit = onEdit !== undefined && trial.editable && (phase.kind === 'between' || phase.kind === 'finished');
    const right =
        trial.status === 'scored'
            ? timeout && (trial.label_ids ?? []).includes(timeout.id)
                ? 'Timeout'
                : seconds !== null
                  ? formatDuration(seconds)
                  : ''
            : trial.status === 'skipped'
              ? 'Skipped'
              : isCurrent && phase.kind === 'running'
                ? 'Now'
                : isCurrent && phase.kind === 'starting'
                  ? 'Starting'
                  : isCurrent && phase.kind === 'stopping'
                    ? 'Stopping'
                    : '';
    const slot = trialSlot(evaluation, trial);
    const displayName = modelDisplayName(evaluation, slot);
    const tileSlotStyle = model?.color ? slotStyle(slot, model.color) : undefined;
    const multi = isMultiEval(evaluation);
    const counts = multi ? trialItemCounts(trial, evaluation.multi_eval) : null;
    const inner = (
        <>
            <span className={classes.tileTop}>
                <b>{trialNumber(trial.index)}</b>
                <SlotSwatch slot={slot} color={model?.color} />
                <span className={classes.tileModel}>{displayName}</span>
            </span>
            <span className={classes.tileBottom}>
                <span>Scene {sceneNumber(evaluation, trial.scene_id)}</span>
                <span>
                    {trial.status === 'scored' && counts
                        ? `${formatItemFraction(counts.succeeded, counts.total)}${right ? ` · ${right}` : ''}`
                        : right}
                </span>
                {trial.status === 'scored' && (
                    <span
                        className={clsx(
                            classes.mark,
                            trial.result === 'success' ? classes.ok : counts?.isPartial ? classes.partial : classes.fail
                        )}
                    >
                        {trial.result === 'success' ? <Checkmark /> : counts?.isPartial ? '◐' : <Close />}
                    </span>
                )}
            </span>
        </>
    );
    const title = canEdit
        ? `${displayName} · Scene ${sceneNumber(evaluation, trial.scene_id)} — click to edit labels or re-run`
        : `${displayName} · Scene ${sceneNumber(evaluation, trial.scene_id)}`;
    if (canEdit) {
        return (
            <button
                type='button'
                className={clsx(classes.tile, slotClass(slot))}
                style={{ cursor: 'pointer', textAlign: 'start', font: 'inherit', ...tileSlotStyle }}
                data-current={isCurrent}
                data-status={trial.status}
                title={title}
                data-testid={`queue-${trialNumber(trial.index)}`}
                onClick={() => onEdit(trial)}
            >
                {inner}
            </button>
        );
    }
    return (
        <div
            className={clsx(classes.tile, slotClass(slot))}
            style={tileSlotStyle}
            data-current={isCurrent}
            data-status={trial.status}
            title={title}
            data-testid={`queue-${trialNumber(trial.index)}`}
        >
            {inner}
        </div>
    );
};

/** The trial queue: number, model, scene and result of every trial; click any scored tile to edit or re-run. */
const Queue = ({
    evaluation,
    run,
    onEdit,
}: {
    evaluation: SchemaEvaluation;
    run: RunController;
    onEdit: (trial: SchemaEvaluationTrial) => void;
}) => (
    <div className={classes.queue} aria-label='Trials'>
        {(evaluation.trials ?? []).map((trial) => (
            <QueueTile
                key={trial.index}
                evaluation={evaluation}
                trial={trial}
                phase={run.phase}
                isCurrent={run.trial?.index === trial.index && run.phase.kind !== 'finished'}
                onEdit={onEdit}
            />
        ))}
    </div>
);

/** Results so far, over the cameras: each model's trials by scene, and its score. */
const ResultsSoFar = ({ evaluation, onClose }: { evaluation: SchemaEvaluation; onClose: () => void }) => {
    const trials = evaluation.trials ?? [];
    return (
        <section className={classes.results} aria-label='Results so far'>
            <div className={classes.resultsHead}>
                <h2>Results so far</h2>
                <span className={classes.dim}>
                    {trials.filter((trial) => trial.status === 'scored').length} of {trials.length} scored
                </span>
                <span className={classes.spacer} />
                <Button variant='secondary' onPress={onClose}>
                    Cameras
                </Button>
            </div>
            <table className={classes.resultsGrid}>
                <thead>
                    <tr>
                        <th />
                        {evaluation.scenes.map((scene, index) => (
                            <th key={scene.id}>Scene {index + 1}</th>
                        ))}
                        <th />
                    </tr>
                </thead>
                <tbody>
                    {evaluation.models.map((model, slot) => {
                        const own = trials.filter((trial) => trialBelongsToSlot(evaluation, trial, slot));
                        const done = own.filter((trial) => trial.status === 'scored');
                        const multi = isMultiEval(evaluation);
                        const itemAgg = multi ? aggregateItems(own, evaluation.multi_eval) : null;
                        return (
                            <tr key={`${model.model_id}-${slot}`}>
                                <th>
                                    <SlotSwatch slot={slot} color={model.color} /> {modelDisplayName(evaluation, slot)}
                                </th>
                                {evaluation.scenes.map((scene) => (
                                    <td key={scene.id}>
                                        {own
                                            .filter((trial) => trial.scene_id === scene.id)
                                            .map((trial) => {
                                                const counts = multi
                                                    ? trialItemCounts(trial, evaluation.multi_eval)
                                                    : null;
                                                return (
                                                    <span
                                                        key={trial.index}
                                                        className={clsx(
                                                            classes.mark,
                                                            trial.status !== 'scored'
                                                                ? classes.todo
                                                                : trial.result === 'success'
                                                                  ? classes.ok
                                                                  : counts?.isPartial
                                                                    ? classes.partial
                                                                    : classes.fail
                                                        )}
                                                    >
                                                        {trial.status === 'scored' &&
                                                            (counts ? (
                                                                formatItemFraction(counts.succeeded, counts.total)
                                                            ) : trial.result === 'success' ? (
                                                                <Checkmark />
                                                            ) : (
                                                                <Close />
                                                            ))}
                                                    </span>
                                                );
                                            })}
                                    </td>
                                ))}
                                <td>
                                    {itemAgg !== null ? (
                                        <span className={classes.multiModelSummary}>
                                            <b>{`${itemAgg.succeeded}/${itemAgg.total} items`}</b>
                                            <span className={classes.dim}>
                                                {` · ${done.filter((t) => t.result === 'success').length}/${
                                                    done.length
                                                } full`}
                                            </span>
                                        </span>
                                    ) : (
                                        <ScoreDots
                                            successes={done.filter((trial) => trial.result === 'success').length}
                                            n={done.length}
                                            planned={own.length}
                                            isFinished={done.length === own.length}
                                        />
                                    )}
                                </td>
                            </tr>
                        );
                    })}
                </tbody>
            </table>
        </section>
    );
};

/** What the panel says while a stop is unacknowledged: leaving once held, still stopping, ending the session. */
const StoppingBanner = ({
    leave,
    onEnd,
    isStopping,
    canResume,
}: {
    leave: LeaveController;
    onEnd: () => void;
    isStopping: boolean;
    /** Between trials: a session still latched from a departure can be resumed here. */
    canResume: boolean;
}) => (
    <>
        {leave.isHolding && leave.leave === 'idle' && !leave.isStuck && (
            <div className={classes.banner} data-tone='info' role='status'>
                Holding…
            </div>
        )}
        {canResume && leave.isDeparting && !leave.isHolding && leave.leave === 'idle' && !leave.isStuck && (
            <div className={classes.banner} data-tone='info' role='status'>
                <span className={classes.bannerText}>Arm held for leaving</span>
                <Button variant='secondary' onPress={leave.stay}>
                    Resume
                </Button>
            </div>
        )}
        {leave.leave === 'leaving' && (
            <div className={classes.banner} data-tone='info' role='status'>
                Leaving once the arm is held
            </div>
        )}
        {leave.isStuck && leave.leave !== 'ending' && (
            <div className={classes.banner} data-tone='bad' role='alert'>
                <span className={classes.bannerText}>
                    {isStopping ? 'Still stopping' : 'Arm not confirmed held'}
                    <small>If the arm moves, use its emergency stop</small>
                </span>
                {!isStopping && !leave.isHolding && (
                    <Button variant='secondary' onPress={leave.stay}>
                        Stay
                    </Button>
                )}
                <Button variant='negative' onPress={onEnd}>
                    End session…
                </Button>
            </div>
        )}
        {leave.leave === 'ending' && (
            <div className={classes.banner} data-tone='bad' role='status'>
                Ending session…
            </div>
        )}
    </>
);

const RunView = ({ evaluation }: { evaluation: SchemaEvaluation }) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const { state, send } = useRuntimeSession();
    const run = useRun(evaluation);
    const [isResultsOpen, setResultsOpen] = useState(false);
    /** Shared alignment overlay across live cameras: on as edges from the start, C toggles, chip opens settings. */
    const alignment = useSceneAlignment(project_id);
    const [editing, setEditing] = useState<SchemaEvaluationTrial | null>(null);
    const [isFinishing, setIsFinishing] = useState(false);
    const [isEnding, setIsEnding] = useState(false);
    const leave = useLeave(evaluation, run);
    const restPill: ArmPillKind =
        leave.leave === 'ending'
            ? 'ending'
            : leave.isUnknown
              ? leave.leave === 'leaving'
                  ? 'checking'
                  : 'off'
              : state?.control?.type === 'teleop'
                ? 'leader'
                : 'held';
    const runAgain = $api.useMutation('post', RUN_AGAIN);
    const resetToDraft = $api.useMutation('post', RESET_TO_DRAFT);
    const resetArm = $api.useMutation('post', RESET_SCENE);
    const [isEditingSetup, setIsEditingSetup] = useState(false);
    const guarded = isGuarded(run.phase);
    const trials = evaluation.trials ?? [];
    const notRun = trials.filter((trial) => trial.status === 'pending').length;
    const shown = run.trial ? run.trial.index + 1 : trials.length;

    useEffect(() => {
        if (guarded) {
            setResultsOpen(false);
        }
    }, [guarded]);

    const { isSimulated, isKnown } = useIsSimulatedRobot();
    const isRealArm = isKnown && !isSimulated;
    const readings = useArmReadings();
    const armJoints = (state?.environment?.joints ?? [])
        .filter(({ role }) => (role ?? 'arm') === 'arm')
        .map(({ name }) => name);
    const isLeaderInControl = state?.control?.type === 'teleop';
    // A follower-only arm (no leader configured) has nothing to match: its follower reading alone gates Start.
    const hasLeader = state?.environment?.leader_id != null;
    const fresh = readings.freshFor(hasLeader && !isLeaderInControl);
    const followerKey = [
        state?.environment?.environment_id,
        state?.environment?.robot_id,
        state?.environment_generation,
    ].join(':');
    // A real arm starts on a fresh follower reading (no leader takeover required), and not while resetting the arm.
    const armReady =
        state?.environment != null &&
        (!isRealArm || readings.isFollowerFresh) &&
        !resetArm.isPending &&
        !leave.isInhibited;
    const [takeoverError, setTakeoverError] = useState<string | null>(null);
    const [isTakingOver, setIsTakingOver] = useState(false);
    const [isMovingToStart, setIsMovingToStart] = useState(false);
    const moveCancelRef = useRef(false);
    const [resetArmError, setResetArmError] = useState<{ trial: string; message: string } | null>(null);
    const between = run.phase.kind === 'between';
    const trialKey = run.trial ? `${run.trial.index}:${run.trial.attempt ?? 0}` : '';
    const activeResetArmError =
        resetArmError !== null && resetArmError.trial === trialKey ? resetArmError.message : null;
    // Armed once per trial in hand: the server hands the arm to the leader within 3° on fresh readings, by itself.
    const armKey =
        isRealArm &&
        between &&
        !leave.isInhibited &&
        hasLeader &&
        !isLeaderInControl &&
        fresh &&
        readings.alignment?.comparable &&
        readings.alignment.unit === 'deg' &&
        run.trial
            ? `${run.trial.index}:${run.trial.attempt ?? 0}`
            : null;
    useEffect(() => {
        if (armKey !== null) {
            void send({ command: 'take_over_when_aligned', within_deg: Math.min(WITHIN_DEG, TAKEOVER_MAX_DEG) });
        }
    }, [armKey, send]);
    const poseOffset =
        isRealArm && readings.isFollowerFresh
            ? poseOffsets(readings.observation, trialScene(evaluation, run.trial), armJoints)
            : null;
    const startOffset = poseOffset && poseOffset.length > 0 ? Math.round(Math.abs(poseOffset[0].delta)) : null;
    const willMoveToStart = isRealArm && startOffset !== null && startOffset > WITHIN_DEG;

    const moveFollowerToStartPose = async (): Promise<boolean> => {
        if (!run.trial || !state?.session_id) {
            return false;
        }
        setResetArmError(null);
        try {
            if (isLeaderInControl) {
                const held = await send({ command: 'set_control', control: null });
                if (!held.ok) {
                    setResetArmError({
                        trial: trialKey,
                        message: held.error?.message ?? 'Could not hold the arm before resetting',
                    });
                    return false;
                }
            }
            await resetArm.mutateAsync({
                params: { path: { project_id, evaluation_id: evaluation.id ?? '', index: run.trial.index } },
                body: { session_id: state.session_id, arm: true, objects: false },
            });
            return true;
        } catch (error) {
            setResetArmError({
                trial: trialKey,
                message: errorMessage(error, 'Could not move the arm to start pose'),
            });
            return false;
        }
    };

    const onStartTrial = async () => {
        if (!isReady || isMovingToStart) {
            return;
        }
        if (!willMoveToStart) {
            await run.startTrial();
            return;
        }
        moveCancelRef.current = false;
        setIsMovingToStart(true);
        const moved = await moveFollowerToStartPose();
        setIsMovingToStart(false);
        if (!moved || moveCancelRef.current) {
            return;
        }
        await run.startTrial();
    };

    const onCancelMoveToStart = () => {
        moveCancelRef.current = true;
        void send({ command: 'set_control', control: null });
        setIsMovingToStart(false);
    };

    const isReady = isReadyToStart(run, armReady);
    const latest = latestScored(evaluation);
    const editable =
        latest?.editable && (run.phase.kind === 'between' || run.phase.kind === 'finished') ? latest : null;
    const isRunning = run.phase.kind === 'running';
    // While Results cover the cameras there is nothing to compare on.
    const compare = isResultsOpen ? undefined : () => alignment.setVisible(!alignment.visible);
    const labelKeys =
        isRunning && run.trial
            ? Object.fromEntries(
                  evaluation.labels
                      .filter((label) => label.key && label.builtin !== 'timeout')
                      .map((label) => [
                          (label.key ?? '').toLowerCase(),
                          () => run.toggleLabel(label.id, !(run.trial?.label_ids ?? []).includes(label.id)),
                      ])
              )
            : {};
    useRunKeys({
        // While Results cover the cameras, Space only uncovers them; the next one starts.
        space: isResultsOpen
            ? () => setResultsOpen(false)
            : isReady && !isMovingToStart
              ? () => void onStartTrial()
              : undefined,
        success: isRunning
            ? isMultiEval(evaluation)
                ? () => run.tallyItem('success')
                : () => void run.scoreTrial('success')
            : undefined,
        fail: isRunning
            ? isMultiEval(evaluation)
                ? () => run.tallyItem('fail')
                : () => void run.scoreTrial('fail')
            : undefined,
        stop: isMovingToStart
            ? onCancelMoveToStart
            : isRunning || run.phase.kind === 'starting'
              ? () => void run.abortTrial()
              : undefined,
        edit: editable ? () => setEditing(editable) : undefined,
        note: editable ? () => setEditing(editable) : undefined,
        // The operator's word on the scene: never a measurement of the arm's pose.
        ready: run.phase.kind === 'between' && !isSimulated ? () => run.setSceneReady(!run.sceneReady) : undefined,
        compare,
        labels: labelKeys,
    });

    const onRunAgain = async () => {
        const draft = await runAgain.mutateAsync({
            params: { path: { project_id, evaluation_id: evaluation.id ?? '' } },
        });
        const handover: SetupLocationState = { sceneSetChange: draft.scene_set };
        navigate(newEvaluationUrl(project_id, { draftId: draft.id }), { state: handover });
    };

    const onResetToDraft = async () => {
        setIsEditingSetup(false);
        const draft = await resetToDraft.mutateAsync({
            params: { path: { project_id, evaluation_id: evaluation.id ?? '' } },
        });
        const handover: SetupLocationState = { sceneSetChange: draft.scene_set };
        navigate(newEvaluationUrl(project_id, { draftId: draft.id }), { state: handover });
    };

    return (
        <>
            <WorkspaceHeader
                onBack={() => leave.request(null)}
                title={evaluation.scene_set_name || evaluation.name}
                subtitle={formatWhen(evaluationWhen(evaluation))}
                robot={
                    <span className={classes.robot}>
                        <span className={classes.robotDot} data-state={state?.environment ? 'on' : 'off'} aria-hidden />
                        {state?.environment?.name ?? 'Robot'}
                    </span>
                }
            >
                <span className={classes.progress} data-testid='trial-progress'>
                    {run.phase.kind === 'finished' ? (
                        `${trials.filter((trial) => trial.status === 'scored').length} of ${trials.length} scored`
                    ) : (
                        <>
                            Trial <b>{trialNumber(shown - 1)}</b> / {String(trials.length).padStart(2, '0')}
                        </>
                    )}
                </span>
                <Button
                    variant='secondary'
                    style='outline'
                    isDisabled={guarded}
                    aria-pressed={isResultsOpen}
                    onPress={() => setResultsOpen(!isResultsOpen)}
                >
                    <Icon>
                        <List />
                    </Icon>
                    <Text>Results</Text>
                </Button>
                <MenuTrigger>
                    <ActionButton isQuiet aria-label='More'>
                        <MoreMenu />
                    </ActionButton>
                    <Menu
                        disabledKeys={
                            guarded || isMovingToStart
                                ? ['leave', 'finish', 'edit', 'clone', 'reset-draft']
                                : run.phase.kind === 'finished'
                                  ? ['finish']
                                  : []
                        }
                        onAction={(key) => {
                            if (key === 'leave') {
                                leave.request(null);
                            } else if (key === 'finish') {
                                setIsFinishing(true);
                            } else if (key === 'edit') {
                                navigate(newEvaluationUrl(project_id, { editId: evaluation.id ?? '' }));
                            } else if (key === 'clone') {
                                void onRunAgain();
                            } else if (key === 'reset-draft') {
                                setIsEditingSetup(true);
                            }
                        }}
                    >
                        <Item key='leave'>Leave, resume later</Item>
                        <Item key='finish'>Finish early…</Item>
                        <Item key='edit'>Edit setup</Item>
                        <Item key='clone'>Clone &amp; edit</Item>
                        <Item key='reset-draft'>Reset &amp; delete results…</Item>
                    </Menu>
                </MenuTrigger>
            </WorkspaceHeader>
            <main className={classes.body}>
                <div className={classes.left}>
                    {isResultsOpen ? (
                        <ResultsSoFar evaluation={evaluation} onClose={() => setResultsOpen(false)} />
                    ) : (
                        <Stage evaluation={evaluation} run={run} alignment={alignment} />
                    )}
                    <Queue evaluation={evaluation} run={run} onEdit={setEditing} />
                </div>
                <RunPanel
                    evaluation={evaluation}
                    run={run}
                    restPill={restPill}
                    armReady={armReady}
                    armSteps={
                        isRealArm && between ? (
                            <ArmSteps
                                canTakeOver={!leave.isInhibited}
                                scene={trialScene(evaluation, run.trial)}
                                isLeaderInControl={isLeaderInControl}
                                onTakeOverNow={() => setIsTakingOver(true)}
                                onResetArm={() => void moveFollowerToStartPose()}
                                isResettingArm={resetArm.isPending || isMovingToStart}
                                resetArmError={activeResetArmError}
                                onReconnect={() => void send({ command: 'reload_environment' })}
                                alignment={readings.alignment}
                                observation={readings.observation}
                                fresh={readings.isFollowerFresh}
                                hasLeader={hasLeader}
                                armJoints={armJoints}
                                error={takeoverError}
                            />
                        ) : undefined
                    }
                    willMoveToStart={willMoveToStart}
                    isMovingToStart={isMovingToStart}
                    onStartTrial={() => void onStartTrial()}
                    onStartFromCurrentPose={() => void run.startTrial()}
                    onCancelMoveToStart={onCancelMoveToStart}
                    startNote={
                        willMoveToStart && startOffset !== null
                            ? `Moves arm to start pose (${startOffset}°), then starts · Esc cancels`
                            : null
                    }
                    isCovered={isResultsOpen}
                    onUncover={() => setResultsOpen(false)}
                    onEdit={setEditing}
                    onNote={setEditing}
                    onEndSession={() => setIsEnding(true)}
                    stoppingBanner={
                        <StoppingBanner
                            leave={leave}
                            onEnd={() => setIsEnding(true)}
                            isStopping={run.phase.kind === 'stopping'}
                            canResume={run.phase.kind === 'between'}
                        />
                    }
                    onRunAgain={() => void onRunAgain()}
                />
            </main>
            <DialogContainer onDismiss={() => setEditing(null)}>
                {editing !== null && (
                    <TrialEditorDialog evaluation={evaluation} trial={editing} close={() => setEditing(null)} />
                )}
            </DialogContainer>
            <DialogContainer onDismiss={leave.keepRunning}>
                {leave.leave === 'confirm' && run.trial !== null && (
                    <AlertDialog
                        title={`Stop trial ${trialNumber(run.trial.index)} and leave?`}
                        variant='warning'
                        primaryActionLabel='Stop and leave'
                        cancelLabel='Keep running'
                        onPrimaryAction={leave.stopAndLeave}
                        onCancel={leave.keepRunning}
                    >
                        {trialModel(evaluation, run.trial)?.name}
                    </AlertDialog>
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setIsEditingSetup(false)}>
                {isEditingSetup && (
                    <AlertDialog
                        title='Edit this evaluation’s setup?'
                        variant='destructive'
                        primaryActionLabel='Delete results & edit'
                        secondaryActionLabel='Clone instead'
                        cancelLabel='Cancel'
                        onPrimaryAction={() => void onResetToDraft()}
                        onSecondaryAction={() => {
                            setIsEditingSetup(false);
                            void onRunAgain();
                        }}
                    >
                        {`Changing parameters deletes this evaluation’s trial results (${evaluation.n_scored} ` +
                            'scored). Recorded episodes remain in Datasets. Use “Clone instead” to keep this ' +
                            'evaluation intact.'}
                    </AlertDialog>
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setIsTakingOver(false)}>
                {isTakingOver && !leave.isInhibited && (
                    <TakeoverDialog
                        jump={takeoverJump(readings.alignment)}
                        fresh={fresh}
                        followerKey={followerKey}
                        onTakeOver={async (jump) => {
                            // The bound the operator confirmed, on the robot it was confirmed on: the server grants
                            // teleop only within it, on fresh readings (a jump it can't measure goes unbounded).
                            const ack = await send({
                                command: 'set_control',
                                control: { type: 'teleop' } as never,
                                ...(jump === null ? {} : { within_deg: Math.max(1, jump.degrees) }),
                                environment_generation: state?.environment_generation ?? 0,
                            });
                            const code = ack.error?.error_code ?? null;
                            // The arm could not be released to the leader (``release_failed``): said on the step.
                            setTakeoverError(
                                ack.ok || code === 'session_departing' || (code !== null && ASK_AGAIN.has(code))
                                    ? null
                                    : (ack.error?.message ?? 'The arm was not released')
                            );
                            return ack.ok ? 'done' : code !== null && ASK_AGAIN.has(code) ? 'ask-again' : 'done';
                        }}
                    />
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setIsEnding(false)}>
                {isEnding && (
                    <AlertDialog
                        title='End session?'
                        variant='destructive'
                        primaryActionLabel='End session'
                        cancelLabel='Cancel'
                        onPrimaryAction={() => void leave.endSession()}
                    >
                        {run.phase.kind === 'stopping'
                            ? `Trial ${run.trial ? trialNumber(run.trial.index) : ''} isn’t saved`
                            : 'The robot’s session ends'}
                    </AlertDialog>
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setIsFinishing(false)}>
                {isFinishing && (
                    <AlertDialog
                        title='Finish now?'
                        variant='confirmation'
                        primaryActionLabel='Finish'
                        cancelLabel='Cancel'
                        onPrimaryAction={() => void leave.finishEarly()}
                    >
                        {notRun === 1 ? '1 trial won’t be run' : `${notRun} trials won’t be run`}
                    </AlertDialog>
                )}
            </DialogContainer>
        </>
    );
};

/** ``/evaluations/:evaluation_id/run``: the evaluation's trials, one at a time, on its robot. */
export const RunPage = () => {
    const { project_id } = useProjectId();
    const evaluation_id = useEvaluationId();
    const { data: evaluation, error, isPending } = useEvaluation(project_id, evaluation_id, { poll: true });
    const { setEnvironmentId } = useWorkspaceRobot();
    const environmentId = evaluation?.environment_id ?? null;

    // The run is on the evaluation's robot: the one the operator picked in setup.
    useEffect(() => {
        if (environmentId !== null) {
            setEnvironmentId(environmentId);
        }
    }, [environmentId, setEnvironmentId]);

    if (isPending) {
        return <Loading mode='inline' />;
    }
    if (evaluation === undefined) {
        return (
            <>
                <WorkspaceHeader backHref={paths.project.evaluations.index({ project_id })} title='Evaluation' />
                {isNotFound(error) || error !== null ? <EvaluationNotFound /> : <Loading mode='inline' />}
            </>
        );
    }
    return <RunView evaluation={evaluation} />;
};
