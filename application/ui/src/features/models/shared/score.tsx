import { Tooltip, TooltipTrigger } from '@geti-ui/ui';
import { clsx } from 'clsx';

import { SchemaLineageScore } from '../../../api/openapi-spec';

import classes from './score.module.css';

/** Up to this many trials get a dot each; more read as a fraction only. */
const MAX_DOTS = 12;

/** One dot per planned trial: successes, then fails, then the ones not run (hollow). */
export const ScoreDots = ({ score }: { score: Pick<SchemaLineageScore, 'successes' | 'n' | 'planned'> }) => {
    const planned = Math.max(score.planned, score.n);
    if (planned === 0 || planned > MAX_DOTS) {
        return null;
    }
    return (
        <span className={classes.dots} aria-hidden>
            {Array.from({ length: planned }, (_, index) => (
                <i
                    key={index}
                    className={clsx(
                        index < score.successes ? classes.success : index < score.n ? classes.fail : classes.notRun
                    )}
                />
            ))}
        </span>
    );
};

/** "1 success · 1 of 3 run": what ran of what was planned, never a rate. */
const ranText = ({ successes, n, planned }: Pick<SchemaLineageScore, 'successes' | 'n' | 'planned'>) =>
    `${successes} success${successes === 1 ? '' : 'es'} · ${n} of ${planned} run`;

/** "3/3 ●●●", with Unfinished or Finished early when the run did not end as planned. */
export const Score = ({ score, source }: { score: SchemaLineageScore; source?: string }) => {
    // Never a rate for a run that did not end as planned: what ran, out of what was planned.
    const tag = score.finished_early ? 'Finished early' : !score.finished ? 'Unfinished' : null;
    const content = (
        <span className={classes.score} data-testid='score'>
            <span className={classes.fraction}>
                {score.finished && !score.finished_early ? `${score.successes}/${score.n}` : ranText(score)}
            </span>
            <ScoreDots score={score} />
            {tag && <span className={classes.tag}>{tag}</span>}
        </span>
    );
    if (!source) {
        return content;
    }
    return (
        <TooltipTrigger>
            <button type='button' className={classes.trigger}>
                {content}
            </button>
            <Tooltip>{source}</Tooltip>
        </TooltipTrigger>
    );
};
