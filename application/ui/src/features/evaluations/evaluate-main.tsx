import { ReactNode } from 'react';

import { useEvaluationContext } from './evaluation-context';

import classes from './evaluate-main.module.css';

/**
 * The workspace's main column. Outside an evaluation it is the live view only; the view stays mounted in
 * every mode, so switching modes keeps the dock as it was.
 */
export const EvaluateMain = ({ children }: { children: ReactNode }) => {
    const { isActive, evaluationId } = useEvaluationContext();
    const isRunning = isActive && evaluationId !== null;

    return (
        <div className={classes.main}>
            <div className={classes.viewer}>{children}</div>
            {isRunning && null}
        </div>
    );
};
