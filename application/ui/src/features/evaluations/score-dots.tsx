import { clsx } from 'clsx';

import classes from './score-dots.module.css';

/** Up to this many trials get a dot each; more read as text only. */
export const MAX_DOTS = 12;

/** The dots' order everywhere: successes, then fails, then the trials not run (hollow). */
export const dotResults = (successes: number, n: number, planned: number): ('success' | 'fail' | null)[] => [
    ...Array.from({ length: successes }, () => 'success' as const),
    ...Array.from({ length: Math.max(0, n - successes) }, () => 'fail' as const),
    ...Array.from({ length: Math.max(0, planned - n) }, () => null),
];

/** One dot per planned trial, coloured by its result, hollow when not run. The same everywhere a score shows. */
export const Dots = ({ successes, n, planned }: { successes: number; n: number; planned: number }) => {
    const dots = dotResults(successes, n, Math.max(planned, n));
    if (dots.length === 0 || dots.length > MAX_DOTS) {
        return null;
    }
    return (
        <span className={classes.dots} aria-hidden data-testid='score-dots'>
            {dots.map((result, index) => (
                <i
                    key={index}
                    className={clsx(result === 'success' && classes.ok, result === 'fail' && classes.fail)}
                />
            ))}
        </span>
    );
};

/**
 * "3/3 ●●●": successes over scored trials, and the dots. An unfinished score reads "1 success · 1 of 3 run": never a
 * rate.
 */
export const ScoreDots = ({
    successes,
    n,
    planned,
    isFinished = true,
}: {
    successes: number;
    n: number;
    planned: number;
    isFinished?: boolean;
}) => {
    const text = isFinished
        ? `${successes}/${n}`
        : `${successes} success${successes === 1 ? '' : 'es'} · ${n} of ${planned} run`;
    return (
        <span className={classes.score} aria-label={text}>
            <span className={classes.text}>{text}</span>
            <Dots successes={successes} n={n} planned={planned} />
        </span>
    );
};
