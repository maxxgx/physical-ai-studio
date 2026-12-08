import { clsx } from 'clsx';

import classes from './score-dots.module.css';

export type DotResult = 'success' | 'fail' | null;

/**
 * "3/3 ●●●": successes over scored trials, and one dot per planned trial (green success, orange fail, hollow not run).
 * An unfinished score reads "1 success · 1 of 3 run": never a rate.
 */
export const ScoreDots = ({
    successes,
    n,
    planned,
    results,
    isFinished = true,
}: {
    successes: number;
    n: number;
    planned: number;
    /** Each planned trial's result, in order; ``null`` for one not run. */
    results?: DotResult[];
    isFinished?: boolean;
}) => {
    const dots = results ?? [
        ...Array.from({ length: successes }, () => 'success' as const),
        ...Array.from({ length: n - successes }, () => 'fail' as const),
        ...Array.from({ length: Math.max(0, planned - n) }, () => null),
    ];
    const text = isFinished
        ? `${successes}/${n}`
        : `${successes} success${successes === 1 ? '' : 'es'} · ${n} of ${planned} run`;
    return (
        <span className={classes.score} aria-label={text}>
            <span className={classes.text}>{text}</span>
            {dots.length <= 12 && (
                <span className={classes.dots} aria-hidden>
                    {dots.map((result, index) => (
                        <i
                            key={index}
                            className={clsx(result === 'success' && classes.ok, result === 'fail' && classes.fail)}
                        />
                    ))}
                </span>
            )}
        </span>
    );
};
