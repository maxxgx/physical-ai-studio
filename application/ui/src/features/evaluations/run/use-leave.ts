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

/** Whether a stop's hold is acknowledged: the live trial's ``held_at`` (the stop answers once the arm holds). */
export const isStopHeld = (phase: RunPhase) => phase.kind === 'stopping' && !!phase.live?.held_at;

/** Between trials, saving the last one, or after the last: nothing of the evaluation drives the arm, but the leader
 * (teleop) or an armed takeover may. Leaving from here needs a ``release_and_hold`` receipt. */
const isAtRest = (phase: RunPhase) => phase.kind === 'between' || phase.kind === 'finished' || phase.kind === 'saving';

/** Whether a trial is in the model's hands or being stopped: leaving must stop it first. */
const isDriving = (phase: RunPhase) => phase.kind === 'running' || phase.kind === 'starting';

export type LeaveState = 'idle' | 'confirm' | 'leaving' | 'ending';

/**
 * Every way out of the run page (Back, browser back, the header tabs and links, Open results, Run again, ⋮ Leave)
 * leaves only on a receipt that the arm is held. While the model drives, the operator confirms Stop and leave, which
 * stops the trial like Esc. At rest, the session's ``release_and_hold`` takes the follower from whatever drives it
 * (the leader too), disarms a takeover, and answers with ``held_at`` once the arm holds: only that lets the page go.
 * Nothing leaves on a timer. A stop unacknowledged for 5 s, or a hold the session could not confirm, offers End
 * session…, which leaves once the teardown is confirmed.
 */
export const useLeave = (evaluation: SchemaEvaluation, run: RunController) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const { state, send } = useRuntimeSession();
    const results = paths.project.evaluations.show({ project_id, evaluation_id: evaluation.id ?? '' });
    const [leave, setLeave] = useState<{ state: LeaveState; target: string | null }>({ state: 'idle', target: null });
    const end = $api.useMutation('post', '/api/runtime/sessions/{session_id}/end');
    const isConnected = state?.environment != null;
    const current = isConnected ? (state?.session_id ?? null) : null;
    // The session that could last drive the arm. Losing it (the socket dropped, or a new session took its place)
    // says nothing about the arm: the server may still be tearing it down with the leader or the model driving.
    // Only its own hold receipt (back on the same session), its confirmed End, or the server clearing the trial it
    // drove (``live`` clears only once the teardown is confirmed) settles it.
    const [owner, setOwner] = useState<string | null>(null);
    useEffect(() => {
        if (owner === null && current !== null) {
            setOwner(current);
        }
    }, [owner, current]);
    const isLost = owner !== null && current !== owner;
    const ownedLive = useRef(false);
    useEffect(() => {
        if (evaluation.live != null) {
            ownedLive.current = evaluation.live.session_id === owner;
        } else if (isLost && ownedLive.current) {
            ownedLive.current = false;
            setOwner(null);
        }
    }, [evaluation.live, owner, isLost]);
    /** What the arm does is not known: the session that drove it is gone, and nothing confirmed it holds. */
    const isUnknown = isLost || (!isConnected && evaluation.live != null);
    const atRest = isAtRest(run.phase);
    /** The ``release_and_hold`` of this leave: not sent, in flight, held (its receipt came), or refused. */
    const [release, setRelease] = useState<'idle' | 'sending' | 'held' | 'failed'>('idle');
    /**
     * Departing (a leave or Finish early under way): nothing may start or hand the arm to the leader, from before the
     * hold is sent until the page goes or the operator chooses to stay.
     */
    const [isDepartingHere, setIsDeparting] = useState(false);
    /** This page's departure, or the server's latch (``SessionState.departing``) from one before. */
    const isDeparting = isDepartingHere || state?.departing === true;
    /** Free to go now without asking any session: none could drive the arm, and nothing is live. */
    const isFree = !isConnected && !isLost && evaluation.live == null && atRest;
    const isBusy = !isFree || leave.state === 'leaving' || leave.state === 'ending';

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
            if (proceeding.current) {
                return;
            }
            proceeding.current = true;
            if (blocker.state === 'blocked') {
                blocker.proceed();
            } else {
                navigate(target ?? results);
            }
        },
        [blocker, navigate, results]
    );

    /** Ask the session to hold the arm: the receipt's ``held_at``, or ``null`` when the hold is not confirmed. */
    const releaseAndHold = useCallback(async () => {
        setRelease('sending');
        const ack = await send({ command: 'release_and_hold' });
        const held_at = ack.ok && typeof ack.result?.held_at === 'string' ? ack.result.held_at : null;
        setRelease(held_at === null ? 'failed' : 'held');
        return held_at;
    }, [send]);

    const request = (target: string | null) => {
        if (leave.state === 'leaving' || leave.state === 'ending' || release === 'sending') {
            return;
        }
        if (isDriving(run.phase) && !isUnknown) {
            setLeave({ state: 'confirm', target });
            return;
        }
        if (isFree) {
            go(target);
            return;
        }
        setIsDeparting(true);
        setRelease('idle');
        setLeave({ state: 'leaving', target });
    };

    // A blocked navigation is a leave request like Back.
    const blockedTo = blocker.state === 'blocked' ? `${blocker.location.pathname}${blocker.location.search}` : null;
    useEffect(() => {
        if (blockedTo !== null && leave.state === 'idle') {
            request(blockedTo);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [blockedTo]);

    // Leaving: at rest, hold the arm and go on the receipt; a session gone with nothing live, go; otherwise wait (a
    // stop in flight, or a trial whose state is unknown).
    useEffect(() => {
        if (leave.state !== 'leaving') {
            return;
        }
        if (isFree || release === 'held') {
            go(leave.target);
            return;
        }
        // Only the session that drove the arm can say it holds: a lost one needs End (offered at once).
        if (atRest && isConnected && !isLost && release === 'idle') {
            void releaseAndHold();
        }
    }, [leave, atRest, isConnected, isLost, isFree, release, releaseAndHold, go, run.phase]);

    /** Stop and leave: the trial is stopped like Esc (held, discarded, unscored), then held at rest, then it goes. */
    const stopAndLeave = () => {
        setIsDeparting(true);
        setLeave((previous) => ({ state: 'leaving', target: previous.target }));
        void run.abortTrial();
    };

    /** Finish early: the arm is held first (the leader may drive it), then the evaluation is finished. */
    const finishEarly = async () => {
        // Departing before the hold is sent: nothing re-arms the takeover or starts while it is in flight, or after.
        setIsDeparting(true);
        if (isLost) {
            // The session that drove the arm is gone: only its End settles it.
            setRelease('failed');
            return;
        }
        if (isConnected && (await releaseAndHold()) === null) {
            return;
        }
        // Held for Finish, not for a leave: the next way out asks for its own receipt.
        setRelease('idle');
        await run.finishEarly();
    };

    const keepRunning = () => {
        setLeave({ state: 'idle', target: null });
        if (blocker.state === 'blocked') {
            blocker.reset();
        }
    };

    /**
     * Stay (after a hold that was not confirmed) or Resume (the session is still latched from a departure): the
     * explicit return to driving. The server's latch clears on ``resume_control``; Start and takeover come back.
     */
    const stay = () => {
        void send({ command: 'resume_control' });
        setIsDeparting(false);
        setRelease('idle');
        keepRunning();
    };

    // No proof the arm holds after 5 s (a stop, or a hold for leaving or Finish), or a hold the session could not
    // confirm (it waited 15 s): End session… is offered.
    const isStopping = run.phase.kind === 'stopping' && !isStopHeld(run.phase);
    const isWaiting = isStopping || release === 'sending' || (leave.state === 'leaving' && !isFree);
    const [isStuck, setIsStuck] = useState(false);
    useEffect(() => {
        if (!isWaiting) {
            setIsStuck(false);
            return;
        }
        const timer = window.setTimeout(() => setIsStuck(true), STUCK_AFTER_MS);
        return () => window.clearTimeout(timer);
    }, [isWaiting]);
    // End the session that drives the trial (it may be another tab's), else the one that last could drive the arm.
    const session_id = evaluation.live?.session_id ?? owner ?? state?.session_id ?? null;
    const endSession = useCallback(async () => {
        if (session_id === null) {
            return;
        }
        setLeave((previous) => ({ state: 'ending', target: previous.target }));
        // Ended (or already gone, 404): that session no longer drives anything. A replacement that is connected now
        // could, so it must hold (``release_and_hold``) before the page goes: never leave on another session's End.
        const ended = () => {
            setOwner(null);
            if (current !== null && current !== session_id) {
                setRelease('idle');
                setLeave((previous) => ({ state: 'leaving', target: previous.target }));
            } else {
                go(leave.target);
            }
        };
        try {
            await end.mutateAsync({ params: { path: { session_id } } });
            ended();
        } catch (error) {
            const status =
                typeof error === 'object' && error !== null && 'http_status' in error ? error.http_status : null;
            if (status === 404) {
                ended();
            }
            // 504: the teardown is not confirmed; stay on Ending session… and ask again.
        }
    }, [end, go, leave.target, session_id, current]);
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
        isStuck: isStuck || release === 'failed' || (isLost && leave.state === 'leaving'),
        isUnknown,
        isDeparting,
        /** Nothing may start or hand the arm to the leader: departing, or who drives the arm is not known. */
        isInhibited: isDeparting || isUnknown,
        /** A hold for leaving or Finish is in flight: no receipt yet. */
        isHolding: release === 'sending',
        stay,
        finishEarly,
        endSession,
    };
};

export type LeaveController = ReturnType<typeof useLeave>;
