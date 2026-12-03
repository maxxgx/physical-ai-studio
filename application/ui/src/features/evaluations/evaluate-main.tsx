import { ReactNode } from 'react';

import { useProjectId } from '../projects/use-project';
import { useEvaluation } from './api';
import { useEvaluationContext } from './evaluation-context';
import { EvaluationResults } from './results/evaluation-results';
import { RunHeader } from './run/run-header';
import { ScheduleList } from './run/schedule-list';

import classes from './evaluate-main.module.css';

/**
 * The workspace's main column. Outside an evaluation it is the live view only. While one runs, its header sits
 * above the view and its schedule below; results open over both, and the header closes them. The view stays
 * mounted throughout, so the dock keeps its layout.
 */
export const EvaluateMain = ({ children }: { children: ReactNode }) => {
    const { project_id } = useProjectId();
    const { isActive, evaluationId, isResultsOpen } = useEvaluationContext();
    const { data: evaluation } = useEvaluation(project_id, isActive ? evaluationId : null);
    const shown = isActive && evaluation !== undefined ? evaluation : null;

    return (
        <div className={classes.main}>
            {shown && <RunHeader evaluation={shown} />}
            <div className={classes.body}>
                <div className={classes.viewer}>{children}</div>
                {shown && <ScheduleList evaluation={shown} />}
                {shown && isResultsOpen && (
                    <div className={classes.overlay}>
                        <EvaluationResults evaluation={shown} />
                    </div>
                )}
            </div>
        </div>
    );
};
