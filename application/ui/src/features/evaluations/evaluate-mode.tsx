import { Button, Flex, Loading, Text } from '@geti-ui/ui';

import { useProjectId } from '../projects/use-project';
import { useEvaluation } from './api';
import { useEvaluationContext } from './evaluation-context';
import { TrialRunPanel } from './run/trial-run-panel';
import { EvaluationSetup } from './setup/evaluation-setup';

/** The prepared evaluation's trials, one at a time. */
const EvaluationRun = ({ evaluationId }: { evaluationId: string }) => {
    const { project_id } = useProjectId();
    const { setEvaluationId } = useEvaluationContext();
    const { data: evaluation, isPending, isError } = useEvaluation(project_id, evaluationId);

    if (isPending) {
        return <Loading mode='inline' />;
    }
    if (isError || evaluation === undefined) {
        return (
            <Flex direction='column' gap='size-100' alignItems='start'>
                <Text>This evaluation could not be read.</Text>
                <Button variant='secondary' onPress={() => setEvaluationId(null)}>
                    Back to setup
                </Button>
            </Flex>
        );
    }
    return <TrialRunPanel evaluation={evaluation} />;
};

/** Evaluate mode's side bar: the setup, until an evaluation is prepared; then its trials, one at a time. */
export const EvaluateMode = () => {
    const { evaluationId } = useEvaluationContext();

    return evaluationId === null ? <EvaluationSetup /> : <EvaluationRun evaluationId={evaluationId} />;
};
