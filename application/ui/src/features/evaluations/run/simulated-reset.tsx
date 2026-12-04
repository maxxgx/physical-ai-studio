import { useState } from 'react';

import { Button, toast, Tooltip, TooltipTrigger } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial, SchemaSceneResetDone } from '../../../api/openapi-spec';
import { useProjectId } from '../../projects/use-project';
import { useRobotSimulationLaunch } from '../../simulation/robot-simulation';
import { errorMessage } from '../api';
import { trialNumber, trialScene } from './trial-phase';

import classes from './run.module.css';

const RESET_SCENE = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/reset-scene';

/** A confirmation closes by itself: one is shown per reset, and Spectrum toasts otherwise stay until closed. */
export const DONE_TOAST = { timeout: 5_000 };

const OBJECTS_DONE: Record<SchemaSceneResetDone['objects'], string> = {
    seed: 'objects reset to the scene’s seed',
    poses: 'objects put back as in the photo',
    seed_and_poses: 'objects put back as in the photo',
    reset: 'objects reset',
    skipped: '',
};

/** What the last reset did, in a line: "Arm back at the start pose (2.4 s) · objects put back as in the photo". */
export const describeReset = (done: SchemaSceneResetDone) =>
    [
        done.arm === 'moved' ? `Arm back at the start pose (${done.moved_s.toFixed(1)} s)` : null,
        OBJECTS_DONE[done.objects] || null,
    ]
        .filter(Boolean)
        .join(' · ')
        .replace(/^./, (first) => first.toUpperCase());

/**
 * How to reset the scene for the next trial. A simulated follower is reset from here: the arm back to the scene's
 * start pose (kept with its photo, or when its first trial started), then the objects back as the photo shows them.
 * A real arm is reset by hand or with the leader arm: Studio has no Home move for it. Shown only while the trial
 * waits for its reset; what a reset did is said in a toast, so the side bar keeps its height.
 */
export const SimulatedReset = ({
    evaluation,
    trial,
    robot_id,
    session_id,
    isHeld,
    canReset,
    onResetting,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    robot_id: string;
    session_id: string;
    /** Nothing drives the follower (no teleoperation, no model): only then does Studio move it. */
    isHeld: boolean;
    /** The trial waits for its reset (not running, saving or being scored); otherwise nothing is shown. */
    canReset: boolean;
    onResetting: (isResetting: boolean) => void;
}) => {
    const { project_id } = useProjectId();
    const { data: robot } = $api.useQuery('get', '/api/projects/{project_id}/robots/{robot_id}', {
        params: { path: { project_id, robot_id } },
    });
    const isSimulated = useRobotSimulationLaunch(robot?.type ?? '') !== null;
    const reset = $api.useMutation('post', RESET_SCENE);
    const [pending, setPending] = useState<'arm' | 'scene' | null>(null);

    if (robot === undefined || !canReset) {
        return null;
    }
    if (!isSimulated) {
        return <span className={classes.resetHint}>Real arm: reset it by hand or with the leader arm.</span>;
    }

    const start = trialScene(evaluation, trial)?.start;
    const hasStartPose = start?.joints != null && Object.keys(start.joints).length > 0;
    const whyNotArm = !isHeld
        ? 'The leader arm drives the follower: move it with the leader.'
        : hasStartPose
          ? null
          : 'No start pose for this scene yet: it is kept when the photo is taken, or when its first trial starts.';
    const objects =
        start?.sim_objects != null
            ? 'the objects back as in the photo'
            : start?.sim_seed != null
              ? `the objects to seed ${start.sim_seed}`
              : 'the objects to a new layout';
    const sceneTip = whyNotArm === null ? `The arm to the start pose, then ${objects}.` : `Only ${objects}.`;

    const run = async (what: 'arm' | 'scene') => {
        setPending(what);
        onResetting(true);
        try {
            const result = await reset.mutateAsync({
                params: { path: { project_id, evaluation_id: evaluation.id ?? '', index: trial.index } },
                body: { session_id, arm: what === 'arm' || whyNotArm === null, objects: what === 'scene' },
            });
            toast.positive(`Trial ${trialNumber(trial.index)}: ${describeReset(result)}.`, DONE_TOAST);
        } catch (error) {
            toast.negative(errorMessage(error, 'The scene was not reset.'));
        } finally {
            setPending(null);
            onResetting(false);
        }
    };

    return (
        <div className={classes.simResetActions} aria-label='Reset the simulation'>
            <TooltipTrigger>
                <Button
                    variant='secondary'
                    isPending={pending === 'arm'}
                    isDisabled={pending !== null || whyNotArm !== null}
                    onPress={() => void run('arm')}
                >
                    Reset arm
                </Button>
                <Tooltip>{whyNotArm ?? 'Move the arm back to the scene’s start pose.'}</Tooltip>
            </TooltipTrigger>
            <TooltipTrigger>
                <Button
                    variant='secondary'
                    isPending={pending === 'scene'}
                    isDisabled={pending !== null}
                    onPress={() => void run('scene')}
                >
                    Reset scene
                </Button>
                <Tooltip>{sceneTip}</Tooltip>
            </TooltipTrigger>
        </div>
    );
};
