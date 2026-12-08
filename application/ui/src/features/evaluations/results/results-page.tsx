import { Loading } from '@geti-ui/ui';

import { useProjectId } from '../../projects/use-project';
import { useEvaluation } from '../api';
import { EvaluationNotFound } from '../list/evaluations-layout';
import { isNotFound, useEvaluationId } from '../use-evaluation-id';
import { EvaluationResults } from './evaluation-results';

/** ``/evaluations/:evaluation_id``: that evaluation's results, or plainly that there is none. */
export const ResultsPage = () => {
    const { project_id } = useProjectId();
    const evaluation_id = useEvaluationId();
    const { data: evaluation, error, isPending } = useEvaluation(project_id, evaluation_id);

    if (isPending) {
        return <Loading mode='inline' />;
    }
    if (evaluation === undefined) {
        return isNotFound(error) || error !== null ? <EvaluationNotFound /> : <Loading mode='inline' />;
    }
    return <EvaluationResults evaluation={evaluation} />;
};
