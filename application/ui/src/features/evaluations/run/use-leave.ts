import { useCallback, useEffect, useRef, useState } from 'react';

import { useBlocker, useNavigate } from 'react-router';

import { $api } from '../../../api/client';
import { SchemaEvaluation } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { RunPhase } from './run-model';
import { RunController } from './use-run';

/** How long a stop may go unacknowledged before End session… is offered. */
export const STUCK_AFTER_MS = 5000;
/** How often an unconfirmed End session is asked again. */
const END_RETRY_MS = 5000;

/**
 * Whether the arm is known to be held (or nothing drives it): only then may the page go. A stop counts once its hold
 * is acknowledged; a trial the server still has live counts only once the server says it is over. Between trials and
 * after the last one, the session must also be released (see ``useLeave``).
 */
export const isArmHeld = (phase: RunPhase) =>
    phase.kind === 'between' ||
    phase.kind === 'finished' ||
    phase.kind === 'saving' ||
    (phase.kind === 'stopping' && !!phase.live?.held_at);

/** The newest hold the follower confirmed for this evaluation (a stopped trial's ``held_at``), if any. */
export const latestHold = (evaluation: SchemaEvaluation) =>
    [evaluation.live?.held_at, ...(evaluation.trials ?? []).map(({ held_at }) => held_at)]
        .filter((at): at is string => typeof at === 'string')
        .reduce<string | null>(
            (newest, at) => (newest === null || Date.parse(at) > Date.parse(newest) ? at : newest),
            null
        );

/** Whether a trial is in the model's hands or being stopped: leaving must stop it first. */
const isDriving = (phase: RunPhase) => phase.kind === 'running' || phase.kind === 'starting';

export type LeaveState = 'idle' | 'confirm' | 'leaving' | 'ending';

/**
 * Every way out of the run page (Back, browser back, the header tabs and links, ⋮ Leave) leaves only once the arm is
 * held: while the model drives, the operator confirms Stop and leave, which stops the trial like Esc; while a stop is
 * unacknowledged, the page stays on Stopping… with "Leaving once the arm is held". Nothing leaves on a timer. After
 * 5 s of an unacknowledged stop, End session… tears the session down and leaves once that is confirmed.
 */
export const useLeave = (evaluation: SchemaEvaluation, run: RunController) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const { state, send } = useRuntimeSession();
    const results = paths.project.evaluations.show({ project_id, evaluation_id: evaluation.id ?? '' });
    const [leave, setLeave] = useState<{ state: LeaveState; target: string | null }>({ state: 'idle', target: null });
    const end = $api.useMutation('post', '/api/runtime/sessions/{session_id}/end');
    // Between trials (and after the last) the leader may have driven the follower (teleop). Dropping that control only
    // writes a target, so it is a hold only once a fresh receipt comes: a ``held_at`` newer than the one current when
    // the leader was last seen driving. A takeover still armed may hand the arm to the leader at any moment.
    const isFollowingLeader = state?.control?.type === 'teleop';
    const receipt = latestHold(evaluation);
    const [drivenAt, setDrivenAt] = useState<{ receipt: string | null } | null>(null);
    useEffect(() => {
        if (isFollowingLeader) {
            setDrivenAt((current) => (current?.receipt === receipt ? current : { receipt }));
        }
    }, [isFollowingLeader, receipt]);
    const isReceiptFresh =
        drivenAt === null ||
        (receipt !== null && (drivenAt.receipt === null || Date.parse(receipt) > Date.parse(drivenAt.receipt)));
    const atRest = run.phase.kind === 'between' || run.phase.kind === 'finished';
    const isReleased = !isFollowingLeader && state?.takeover == null && isReceiptFresh;
    const held = isArmHeld(run.phase) && (!atRest || isReleased);
    const isConnected = state?.environment != null;
    const isLive = evaluation.live != null || run.phase.kind !== 'between';
    /** The session is gone while the server still has a trial live: what the arm does is not known. */
    const isUnknown = !isConnected && isLive && run.phase.kind !== 'finished';
    const isBusy = !held || isUnknown || leave.state === 'leaving' || leave.state === 'ending';

    // Browser back and in-app links are held up the same way as Back.
    const proceeding = useRef(false);
    const blocker = useBlocker(({ currentLocation, nextLocation }) => {
        if (proceeding.current || currentLocation.pathname === nextLocation.pathname) {
            return false;
        }
        return isBusy;
    });

    const go = useCallback(
        (target: string | null) => {
            proceeding.current = true;
            if (blocker.state === 'blocked') {
                blocker.proceed();
            } else {
                navigate(target ?? results);
            }
        },
        [blocker, navigate, results]
    );

    const request = (target: string | null) => {
        if (leave.state === 'leaving' || leave.state === 'ending') {
            return;
        }
        if (isDriving(run.phase) && !isUnknown) {
            setLeave({ state: 'confirm', target });
            return;
        }
        if (held && !isUnknown) {
            go(target);
            return;
        }
        setLeave({ state: 'leaving', target });
        if (atRest) {
            void release();
        }
    };

    /**
     * Leaving between trials: disarm a waiting takeover (its acknowledgement awaited), then drop the leader's control.
     * Neither is a hold: the page goes once a fresh hold receipt or a confirmed teardown (End session…) comes.
     */
    const release = async () => {
        if (state?.takeover != null) {
            const ack = await send({ command: 'cancel_takeover' });
            if (!ack.ok) {
                return;
            }
        }
        if (isFollowingLeader) {
            await send({ command: 'set_control', control: null });
        }
    };
    // A blocked navigation is a leave request like Back.
    const blockedTo = blocker.state === 'blocked' ? `${blocker.location.pathname}${blocker.location.search}` : null;
    useEffect(() => {
        if (blockedTo !== null && leave.state === 'idle') {
            request(blockedTo);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [blockedTo]);

    // Leave the moment the hold is acknowledged (or the server says the trial is over), never before.
    useEffect(() => {
        if (leave.state === 'leaving' && held && !isUnknown) {
            go(leave.target);
        }
    }, [leave, held, isUnknown, go]);

    /** Stop and leave: the trial is stopped like Esc (held, discarded, unscored), then the page goes. */
    const stopAndLeave = () => {
        setLeave((current) => ({ state: 'leaving', target: current.target }));
        void run.abortTrial();
    };

    const keepRunning = () => {
        setLeave({ state: 'idle', target: null });
        if (blocker.state === 'blocked') {
            blocker.reset();
        }
    };

    // Still stopping, or still not held on the way out, after 5 s: End session… is offered.
    const isStopping = (run.phase.kind === 'stopping' || leave.state === 'leaving') && !held;
    const [isStuck, setIsStuck] = useState(false);
    useEffect(() => {
        if (!isStopping) {
            setIsStuck(false);
            return;
        }
        const timer = window.setTimeout(() => setIsStuck(true), STUCK_AFTER_MS);
        return () => window.clearTimeout(timer);
    }, [isStopping]);

    // End the session that drives the trial (it may be another tab's), not this page's own.
    const session_id = evaluation.live?.session_id ?? state?.session_id ?? null;
    const endSession = useCallback(async () => {
        if (session_id === null) {
            return;
        }
        setLeave((current) => ({ state: 'ending', target: current.target }));
        try {
            await end.mutateAsync({ params: { path: { session_id } } });
            go(leave.target);
        } catch (error) {
            const status =
                typeof error === 'object' && error !== null && 'http_status' in error ? error.http_status : null;
            if (status === 404) {
                // Already gone: nothing holds the session any more.
                go(leave.target);
            }
            // 504: the teardown is not confirmed; stay on Ending session… and ask again.
        }
    }, [end, go, leave.target, session_id]);
    useEffect(() => {
        if (leave.state !== 'ending' || end.isPending) {
            return;
        }
        const timer = window.setTimeout(() => void endSession(), END_RETRY_MS);
        return () => window.clearTimeout(timer);
    }, [leave.state, end.isPending, endSession]);

    return {
        leave: leave.state,
        request,
        stopAndLeave,
        keepRunning,
        isStuck,
        isUnknown,
        endSession,
    };
};

export type LeaveController = ReturnType<typeof useLeave>;
