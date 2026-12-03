import { Suspense } from 'react';

import { ActionButton, Button, Item, Menu, MenuTrigger, ProgressBar, toast } from '@geti-ui/ui';
import { MoreMenu } from '@geti-ui/ui/icons';

import { $api } from '../../../api/client';
import { SchemaEvaluation } from '../../../api/openapi-spec';
import { useProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { useRobotSimulationLaunch } from '../../simulation/robot-simulation';
import { errorMessage, evaluationInvalidates } from '../api';
import { useEvaluationContext } from '../evaluation-context';
import { focusTrial, trialNumber } from './trial-phase';

import shared from '../evaluations.module.css';
import classes from './run.module.css';

/** Whether the follower is a simulated one: real and simulated arms run the same manual workflow. */
const RealOrSim = ({ robot_id }: { robot_id: string }) => {
    const { project_id } = useProjectId();
    const { data: robot } = $api.useQuery('get', '/api/projects/{project_id}/robots/{robot_id}', {
        params: { path: { project_id, robot_id } },
    });
    return <>{useRobotSimulationLaunch(robot?.type ?? '') !== null ? 'Sim' : 'Real'}</>;
};

/** Which evaluation, on what, which trial of how many, and how many are saved (progress moves on save). */
export const RunHeader = ({ evaluation }: { evaluation: SchemaEvaluation }) => {
    const { project_id } = useProjectId();
    const { state, isSettling } = useRuntimeSession();
    const { setResultsOpen, setEvaluationId, isResultsOpen } = useEvaluationContext();
    const update = $api.useMutation('patch', '/api/projects/{project_id}/evaluations/{evaluation_id}', {
        meta: { invalidates: evaluationInvalidates(project_id, evaluation.id ?? '') },
    });
    const focus = focusTrial(evaluation);
    const isFinished = evaluation.status === 'finished';
    const isRunning = (evaluation.trials ?? []).some((trial) => trial.status === 'running');
    const where = state?.environment?.name ?? (isSettling ? '' : 'No environment');

    const onAction = async (key: string) => {
        if (key === 'results') {
            setResultsOpen(true);
        }
        if (key === 'new') {
            setEvaluationId(null);
        }
        if (key === 'end') {
            try {
                await update.mutateAsync({
                    params: { path: { project_id, evaluation_id: evaluation.id ?? '' } },
                    body: { status: 'finished' },
                });
            } catch (error) {
                toast.negative(errorMessage(error, 'The evaluation could not be ended.'));
            }
        }
    };

    return (
        <header className={classes.header}>
            <div className={classes.headerTop}>
                <h2 className={classes.headerTitle}>{evaluation.name}</h2>
                <span className={classes.headerWhere} title={where}>
                    {state?.environment && (
                        <Suspense fallback={null}>
                            <RealOrSim robot_id={state.environment.robot_id} /> ·{' '}
                        </Suspense>
                    )}
                    {where}
                </span>
                <Button variant='secondary' isQuiet onPress={() => setResultsOpen(!isResultsOpen)}>
                    {isResultsOpen ? 'Back to live view' : 'Results'}
                </Button>
                <MenuTrigger>
                    <ActionButton isQuiet aria-label='Evaluation actions'>
                        <MoreMenu />
                    </ActionButton>
                    <Menu
                        onAction={(key) => void onAction(String(key))}
                        disabledKeys={[...(isFinished || isRunning ? ['end'] : []), ...(isRunning ? ['new'] : [])]}
                    >
                        <Item key='results'>View results</Item>
                        <Item key='end'>End evaluation early</Item>
                        <Item key='new'>New evaluation</Item>
                    </Menu>
                </MenuTrigger>
            </div>
            <div className={classes.headerProgress}>
                <span className={classes.trialOf}>
                    {isFinished || focus === null ? (
                        'All trials done'
                    ) : (
                        <>
                            Trial <span className={shared.tabular}>{trialNumber(focus.index)}</span> of{' '}
                            <span className={shared.tabular}>{evaluation.n_trials}</span>
                        </>
                    )}
                </span>
                <span className={classes.saved}>
                    <span className={shared.tabular}>{evaluation.n_scored}</span> saved
                </span>
                <ProgressBar
                    aria-label='Trials saved'
                    value={evaluation.n_scored}
                    maxValue={Math.max(1, evaluation.n_trials)}
                    flex
                    size='S'
                />
            </div>
        </header>
    );
};
