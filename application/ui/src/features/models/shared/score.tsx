import { Tooltip, TooltipTrigger } from '@geti-ui/ui';

import { SchemaLineageScore } from '../../../api/openapi-spec';
import { Dots } from '../../evaluations/score-dots';

import classes from './score.module.css';

/** One dot per planned trial: the same dots as the evaluation pages. */
export const ScoreDots = ({ score }: { score: Pick<SchemaLineageScore, 'successes' | 'n' | 'planned'> }) => (
    <Dots successes={score.successes} n={score.n} planned={score.planned} />
);

/** "1 success · 1 of 3 run": what ran of what was planned, never a rate. */
const ranText = ({ successes, n, planned }: Pick<SchemaLineageScore, 'successes' | 'n' | 'planned'>) =>
    `${successes} success${successes === 1 ? '' : 'es'} · ${n} of ${planned} run`;

/** "3/3" for a run that ended as planned; otherwise "1 of 3 run" (compact, for a lineage node), never a rate. */
export const compactScoreText = (
    score: Pick<SchemaLineageScore, 'successes' | 'n' | 'planned' | 'finished' | 'finished_early'>
) => (score.finished && !score.finished_early ? `${score.successes}/${score.n}` : `${score.n} of ${score.planned} run`);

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
