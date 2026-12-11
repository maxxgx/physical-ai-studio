import { useEffect, useRef, useState, useSyncExternalStore } from 'react';

import { Button, Icon, ProgressCircle, Text } from '@geti-ui/ui';
import { Checkmark, Refresh } from '@geti-ui/ui/icons';

import { SchemaAlignment, SchemaObservationMessage, SchemaScene } from '../../../api/openapi-spec';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';

import classes from './run-page.module.css';

/** Within this many degrees, a joint (and the arm) counts as matched; the server takes over at the same threshold. */
export const WITHIN_DEG = 3;
/** The largest takeover threshold the server accepts (``TakeOverWhenAlignedCommand.within_deg``). */
export const TAKEOVER_MAX_DEG = 3;
/** Readings older than this are stale: no number, no takeover, no Start. */
const STALE_MS = 1000;
/** The oldest follower reading that still counts as fresh, as the server judges it. */
const FRESH_S = 0.5;

/** The names an operator knows the joints by: reBot's, then OpenArm's. Other robots keep their driver's names. */
const JOINT_NAMES: Record<string, string> = {
    shoulder_pan: 'Base',
    shoulder_lift: 'Shoulder',
    elbow_flex: 'Elbow',
    wrist_flex: 'Wrist',
    wrist_yaw: 'Wrist yaw',
    wrist_roll: 'Wrist roll',
    shoulder_pitch: 'Shoulder pitch',
    shoulder_roll: 'Shoulder roll',
    shoulder_yaw: 'Shoulder yaw',
    elbow: 'Elbow',
    wrist_pitch: 'Wrist pitch',
    gripper: 'Gripper',
};

const SIDE = /^(left|right)_/;

/**
 * A joint's driver name without the store's ``.pos`` feature suffix (``shoulder_pan.pos`` → ``shoulder_pan``) and,
 * on a bimanual arm, without its side (``left_elbow.pos`` → ``elbow``).
 */
export const bareJoint = (name: string) => name.replace(/\.pos$/, '').replace(SIDE, '');

/** The arm a bimanual joint belongs to (``left_`` / ``right_``), else ``null``. */
export const jointSide = (name: string): 'left' | 'right' | null =>
    (SIDE.exec(name)?.[1] as 'left' | 'right' | undefined) ?? null;

export const jointName = (name: string) => {
    const bare = bareJoint(name);
    return JOINT_NAMES[bare] ?? bare.replaceAll('_', ' ').replace(/^./, (first) => first.toUpperCase());
};

/** Which way to move a joint, as an arrow: turns for pan, yaw and roll; up and down for lift, flex, pitch, elbow. */
export const jointArrow = (joint: string, move: '+' | '-' | null) => {
    if (move === null) {
        return '';
    }
    const name = bareJoint(joint);
    if (/pan|yaw|roll/.test(name)) {
        return move === '+' ? '↺' : '↻';
    }
    if (/lift|flex|pitch|elbow/.test(name)) {
        return move === '+' ? '↑' : '↓';
    }
    return move;
};

/** The latest observation, and whether it (and the readings in it) is fresh. */
export const useArmReadings = () => {
    const { observations } = useRuntimeSession();
    const observation = useSyncExternalStore(
        (onChange) => observations.subscribe(onChange),
        () => observations.value
    );
    // No message for a second: the readings are stale, whatever the last one said.
    const [isSilent, setIsSilent] = useState(false);
    const last = useRef(observation);
    useEffect(() => {
        last.current = observation;
        setIsSilent(false);
        const timer = window.setTimeout(() => setIsSilent(true), STALE_MS);
        return () => window.clearTimeout(timer);
    }, [observation]);
    const alignment = observation?.alignment ?? null;
    // A fresh follower reading is present, finite and under half a second old; anything missing (no state, no
    // age) is no reading at all, never age zero. Without the leader in control, the alignment must be fresh too.
    const state = observation?.state ?? null;
    const hasReading =
        state !== null &&
        Object.keys(state).length > 0 &&
        Object.values(state).every((value) => Number.isFinite(value));
    const age = observation?.state_age_s;
    const fresh =
        observation !== undefined &&
        !isSilent &&
        hasReading &&
        typeof age === 'number' &&
        Number.isFinite(age) &&
        age <= FRESH_S;
    /** Fresh enough to act on: the follower, and the leader's alignment too when a leader is to be matched. */
    const freshFor = (needsLeader: boolean) => fresh && (!needsLeader || alignment?.fresh === true);
    return { observation: observation ?? null, alignment, freshFor, isFollowerFresh: fresh };
};

interface Offset {
    name: string;
    delta: number;
    move: '+' | '-' | null;
}

/** How far the follower is from the scene's saved pose, arm joints only, largest first; ``null`` without a pose. */
export const poseOffsets = (
    observation: SchemaObservationMessage | null,
    scene: SchemaScene | undefined,
    armJoints: string[]
): Offset[] | null => {
    const target = scene?.start?.joints;
    if (!target || Object.keys(target).length === 0 || !observation?.state) {
        return null;
    }
    return armJoints
        .filter((name) => name in target && name in (observation.state ?? {}))
        .map((name) => {
            const delta = target[name] - (observation.state?.[name] ?? 0);
            return { name, delta, move: Math.abs(delta) < 0.05 ? null : delta > 0 ? ('+' as const) : ('-' as const) };
        })
        .toSorted((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
};

const round = (value: number) => Math.round(Math.abs(value));

export interface Jump {
    degrees: number;
    joint: string;
}

/** How far the arm jumps to the leader on a takeover, by its worst arm joint; ``null`` when they can't be compared. */
export const takeoverJump = (alignment: SchemaAlignment | null): Jump | null => {
    if (alignment === null || alignment.comparable === false || alignment.unit !== 'deg') {
        return null;
    }
    const worst = (alignment.joints ?? []).find(({ role }) => role === 'arm');
    const max = alignment.max_arm ?? null;
    return worst === undefined || max === null ? null : { degrees: round(max), joint: worst.name };
};

const JointList = ({ joints, label }: { joints: Offset[]; label: string }) => (
    <div className={classes.joints} role='list' aria-label={label}>
        {joints.map(({ name, delta, move }) => {
            const within = Math.abs(delta) <= WITHIN_DEG;
            return (
                <span key={name} role='listitem' className={classes.joint} data-within={within} data-joint={name}>
                    <b>{jointName(name)}</b>
                    <span aria-hidden>{within ? '✓' : jointArrow(name, move)}</span>
                    <span>{round(delta)}°</span>
                </span>
            );
        })}
    </div>
);

/** The joints off, largest first; a bimanual arm's in a Left and a Right group. */
const Joints = ({ joints }: { joints: Offset[] }) => {
    if (!joints.some(({ name }) => jointSide(name) !== null)) {
        return <JointList joints={joints} label='Joints' />;
    }
    return (
        <>
            {(['left', 'right'] as const).map((side) => {
                const own = joints.filter(({ name }) => jointSide(name) === side);
                const title = side === 'left' ? 'Left' : 'Right';
                return own.length === 0 ? null : (
                    <div key={side} className={classes.armSide}>
                        <span className={classes.cap}>{title}</span>
                        <JointList joints={own} label={`${title} joints`} />
                    </div>
                );
            })}
        </>
    );
};

const BigNumber = ({ value, label }: { value: number | null; label: string }) => (
    <div className={classes.bigNumber} data-ok={value !== null && value <= WITHIN_DEG} data-testid='arm-number'>
        <span>{value === null ? '—' : `${round(value)}°`}</span>
        <small>{label}</small>
    </div>
);

export interface ArmStepsProps {
    scene: SchemaScene | undefined;
    /** Whether the leader drives the follower now. */
    isLeaderInControl: boolean;
    /** Take over now…: with the jump when the positions compare, else ``null`` (how far is not known). */
    onTakeOverNow: () => void;
    /** Whether Take over now… is offered: not while the page departs (the arm is being held). */
    canTakeOver?: boolean;
    onReconnect: () => void;
    /** Why the last Take over now… failed (the arm was not released), on the step. */
    error?: string | null;
    /** Auto-move the real follower to the scene's saved start pose (opens confirmation first). */
    onResetArm?: () => void;
    /** Whether the follower is currently moving to the start pose. */
    isResettingArm?: boolean;
    /** Why the last automatic arm reset failed, shown on the pose step. */
    resetArmError?: string | null;
    alignment: SchemaAlignment | null;
    observation: SchemaObservationMessage | null;
    /** A fresh follower reading. */
    fresh: boolean;
    /** Whether a leader is configured; without one, a follower-only arm is gated on the follower alone. */
    hasLeader: boolean;
    armJoints: string[];
}

/**
 * The real arm between trials: offers automatic reset to the scene's saved start pose (with confirmation, no leader
 * takeover needed), alongside optional leader takeover when desired. Without fresh readings nothing is measured.
 */
export const ArmSteps = ({
    scene,
    isLeaderInControl,
    onTakeOverNow,
    canTakeOver = true,
    onReconnect,
    error = null,
    onResetArm,
    isResettingArm = false,
    resetArmError = null,
    alignment,
    observation,
    fresh,
    hasLeader,
    armJoints,
}: ArmStepsProps) => {
    const [poseOpen, setPoseOpen] = useState(false);
    const [leaderOpen, setLeaderOpen] = useState(false);
    const isLeaderStale = fresh && hasLeader && !isLeaderInControl && alignment?.fresh !== true;
    if (!fresh) {
        return (
            <div className={classes.armCard} data-tone='bad' data-testid='arm-card'>
                <div className={classes.armHead}>No joint readings</div>
                <BigNumber value={null} label='' />
                <div className={classes.armFoot}>
                    <Button variant='secondary' onPress={onReconnect}>
                        <Icon>
                            <Refresh />
                        </Icon>
                        <Text>Reconnect</Text>
                    </Button>
                </div>
            </div>
        );
    }
    const pose = poseOffsets(observation, scene, armJoints);
    const poseMax = pose === null || pose.length === 0 ? null : Math.abs(pose[0].delta);
    const worstPoseJoint = pose && pose.length > 0 ? jointName(pose[0].name) : null;
    const leaderJoints: Offset[] = (alignment?.joints ?? [])
        .filter(({ role }) => role === 'arm')
        .map(({ name, delta, move }) => ({ name, delta, move }));
    const poseStep =
        pose === null ? (
            <div className={classes.step} data-state='todo' data-testid='pose-step'>
                <span className={classes.stepIcon}>–</span>
                <span className={classes.stepText}>Start pose · Not measured</span>
            </div>
        ) : isResettingArm ? (
            <div className={classes.step} data-state='run' data-testid='pose-step'>
                <span className={classes.stepIcon} aria-hidden>
                    <ProgressCircle size='S' isIndeterminate aria-label='Resetting arm' />
                </span>
                <span className={classes.stepText}>Moving arm to start pose…</span>
            </div>
        ) : (
            <div
                className={classes.disclosure}
                data-tone={poseMax !== null && poseMax > WITHIN_DEG ? 'warn' : 'ok'}
                data-open={poseOpen}
                data-testid='pose-step'
            >
                <button
                    type='button'
                    className={classes.disclosureHead}
                    aria-expanded={poseOpen}
                    onClick={() => setPoseOpen((open) => !open)}
                >
                    <span className={classes.disclosureChev} aria-hidden>
                        ▸
                    </span>
                    <b>Start pose</b>
                    <span className={classes.disclosureSummary}>
                        {poseMax !== null && poseMax > WITHIN_DEG
                            ? `Auto-resets · ${round(poseMax)}° (${worstPoseJoint ?? ''})`
                            : `At start pose · ${round(poseMax ?? 0)}°`}
                    </span>
                </button>
                {resetArmError && (
                    <div className={classes.disclosureBody}>
                        <span className={classes.sub} role='alert'>
                            {resetArmError}
                        </span>
                    </div>
                )}
                {poseOpen && (
                    <div className={classes.disclosureBody}>
                        <BigNumber value={poseMax} label='from start pose' />
                        <Joints joints={pose} />
                        {onResetArm && canTakeOver && poseMax !== null && poseMax > WITHIN_DEG && (
                            <div className={classes.armFoot}>
                                <Button variant='secondary' isQuiet isDisabled={isResettingArm} onPress={onResetArm}>
                                    <Icon>
                                        <Refresh />
                                    </Icon>
                                    <Text>Move to start pose now</Text>
                                </Button>
                            </div>
                        )}
                    </div>
                )}
            </div>
        );

    // No leader configured: nothing to match or take over; the follower's reading alone gates Start.
    if (!hasLeader) {
        return (
            <>
                {poseStep}
                <div className={classes.step} data-state='ok' data-testid='arm-card'>
                    <span className={classes.stepIcon}>
                        <Checkmark />
                    </span>
                    <span className={classes.stepText}>No leader · follower only</span>
                </div>
            </>
        );
    }
    if (isLeaderInControl) {
        return (
            <>
                {poseStep}
                <div className={classes.step} data-state='ok' data-testid='arm-card'>
                    <span className={classes.stepIcon}>
                        <Checkmark />
                    </span>
                    <span className={classes.stepText}>Manual control (Leader) · active</span>
                </div>
            </>
        );
    }
    const maxLeader = alignment?.max_arm ?? null;
    const leaderSummary = isLeaderStale
        ? 'No reading'
        : alignment?.comparable === false || (alignment !== null && alignment.unit !== 'deg')
          ? 'Not comparable'
          : maxLeader !== null
            ? `Off · ${round(maxLeader)}°`
            : 'Off';
    return (
        <>
            {poseStep}
            <div className={classes.disclosure} data-open={leaderOpen} data-testid='arm-card'>
                <button
                    type='button'
                    className={classes.disclosureHead}
                    aria-expanded={leaderOpen}
                    onClick={() => setLeaderOpen((open) => !open)}
                >
                    <span className={classes.disclosureChev} aria-hidden>
                        ▸
                    </span>
                    <b>Manual control (Leader)</b>
                    <span className={classes.disclosureSummary}>{leaderSummary}</span>
                </button>
                {leaderOpen && (
                    <div className={classes.disclosureBody}>
                        {error && (
                            <span className={classes.sub} role='alert'>
                                {error}
                            </span>
                        )}
                        {isLeaderStale ? (
                            <div className={classes.armFoot}>
                                <Button variant='secondary' onPress={onReconnect}>
                                    <Icon>
                                        <Refresh />
                                    </Icon>
                                    <Text>Reconnect</Text>
                                </Button>
                            </div>
                        ) : alignment?.comparable === false || (alignment !== null && alignment.unit !== 'deg') ? (
                            <>
                                <span className={classes.dim}>
                                    Leader and follower positions cannot be compared (
                                    {armJoints.map(jointName).join(' · ')})
                                </span>
                                {canTakeOver && (
                                    <div className={classes.armFoot}>
                                        <Button variant='secondary' isQuiet onPress={onTakeOverNow}>
                                            Take over with leader…
                                        </Button>
                                    </div>
                                )}
                            </>
                        ) : (
                            <>
                                <BigNumber value={maxLeader} label='leader to arm' />
                                <Joints joints={leaderJoints} />
                                {canTakeOver && (
                                    <div className={classes.armFoot}>
                                        <Button
                                            variant='secondary'
                                            isQuiet
                                            isDisabled={takeoverJump(alignment) === null}
                                            onPress={onTakeOverNow}
                                        >
                                            Take over with leader…
                                        </Button>
                                    </div>
                                )}
                            </>
                        )}
                    </div>
                )}
            </div>
        </>
    );
};
