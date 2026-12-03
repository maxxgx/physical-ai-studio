import { Text } from '@geti-ui/ui';

import { useEvaluationContext } from './evaluation-context';
import { EvaluationSetup } from './setup/evaluation-setup';

/** Evaluate mode's side bar: the setup, until an evaluation is prepared; then its trials, one at a time. */
export const EvaluateMode = () => {
    const { evaluationId } = useEvaluationContext();

    if (evaluationId === null) {
        return <EvaluationSetup />;
    }
    return <Text>Evaluation prepared.</Text>;
};
