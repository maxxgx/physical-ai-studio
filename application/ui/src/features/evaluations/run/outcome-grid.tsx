import { ComponentType } from 'react';

import { AlertCircle, CheckmarkCircleOutline, CrossCircle, Human, SortDown, Time } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';

import { SchemaOutcome } from '../../../api/openapi-spec';
import { OutcomeButton, outcomeButtons } from '../outcomes';

import shared from '../evaluations.module.css';
import classes from './run.module.css';

const ICONS: Record<string, ComponentType<{ 'aria-hidden'?: boolean }>> = {
    success: CheckmarkCircleOutline,
    'wrong box': CrossCircle,
    'wrong object': AlertCircle,
    dropped: SortDown,
    timeout: Time,
    'human touch': Human,
};

export const OutcomeIcon = ({ name }: { name: string }) => {
    const IconComponent = ICONS[name] ?? AlertCircle;
    return <IconComponent aria-hidden />;
};

/**
 * One tap per outcome, keys 1–6. Green success, amber task failures, red intervention, always with an icon and
 * a label. The buttons never move or resize between states; they are only enabled or not.
 */
export const OutcomeGrid = ({
    outcomes,
    onScore,
    isEnabled,
    preselected,
    selected,
}: {
    outcomes: SchemaOutcome[];
    onScore: (outcome: OutcomeButton) => void;
    isEnabled: boolean;
    /** Suggested by how the trial ended (the time limit): highlighted, Enter saves it. */
    preselected?: string | null;
    /** Being saved. */
    selected?: string | null;
}) => (
    <div className={classes.outcomes} role='group' aria-label='Score the trial'>
        {outcomeButtons(outcomes).map((outcome) => (
            <button
                key={outcome.name}
                type='button'
                className={clsx(
                    classes.outcome,
                    shared[outcome.tone],
                    preselected === outcome.name && classes.preselected,
                    selected === outcome.name && classes.selectedOutcome
                )}
                disabled={!isEnabled}
                aria-keyshortcuts={outcome.key}
                aria-describedby={preselected === outcome.name ? 'preselected-outcome' : undefined}
                onClick={(event) => {
                    // Off the button, so a later Space or Enter cannot press it again.
                    event.currentTarget.blur();
                    onScore(outcome);
                }}
            >
                <kbd className={classes.outcomeKey}>{outcome.key}</kbd>
                <span className={classes.outcomeIcon}>
                    <OutcomeIcon name={outcome.name} />
                </span>
                <span className={classes.outcomeLabel}>{outcome.label}</span>
            </button>
        ))}
        {preselected && (
            <span id='preselected-outcome' className={classes.visuallyHidden}>
                Suggested: the time limit was reached. Press Enter to save it.
            </span>
        )}
    </div>
);
