import { useEffect } from 'react';

import { Loading } from '@geti-ui/ui';

import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { useEvaluation } from '../api';
import { evaluationWhen, formatWhen } from '../format';
import { EvaluationNotFound } from '../list/evaluations-layout';
import { isNotFound, useEvaluationId } from '../use-evaluation-id';
import { useWorkspaceRobot, WorkspaceHeader } from '../workspace/evaluate-workspace';

/** ``/evaluations/:evaluation_id/run``: the evaluation's trials, one at a time, on its robot. */
export const RunPage = () => {
    const { project_id } = useProjectId();
    const evaluation_id = useEvaluationId();
    const { data: evaluation, error, isPending } = useEvaluation(project_id, evaluation_id);
    const { setEnvironmentId } = useWorkspaceRobot();
    const environmentId = evaluation?.environment_id ?? null;

    // The run is on the evaluation's robot: the one the operator picked in setup.
    useEffect(() => {
        if (environmentId !== null) {
            setEnvironmentId(environmentId);
        }
    }, [environmentId, setEnvironmentId]);

    const back = paths.project.evaluations.show({ project_id, evaluation_id });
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
    return (
        <>
            <WorkspaceHeader
                backHref={back}
                title={evaluation.name}
                subtitle={formatWhen(evaluationWhen(evaluation))}
            />
            <div />
        </>
    );
};
