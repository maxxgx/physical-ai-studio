import { Checkmark } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';

import { SchemaEvaluationLabel } from '../../api/openapi-spec';
import { formatLabelKey } from './labels';

import shared from './evaluations.module.css';

/** A label to toggle on a trial: its name, a check when on, and its key; the colour is only a swatch. */
export const LabelChip = ({
    label,
    isOn,
    isDisabled = false,
    showKey = true,
    onToggle,
}: {
    label: Pick<SchemaEvaluationLabel, 'name' | 'color' | 'key'>;
    isOn: boolean;
    isDisabled?: boolean;
    showKey?: boolean;
    onToggle: () => void;
}) => {
    const key = showKey ? formatLabelKey(label.key) : null;
    return (
        <button
            type='button'
            className={clsx(shared.labelChip, shared[`label_${label.color}`])}
            aria-pressed={isOn}
            aria-keyshortcuts={key ?? undefined}
            disabled={isDisabled}
            onClick={(event) => {
                // Off the button, so a later Space cannot press it again: Space only starts a trial.
                event.currentTarget.blur();
                onToggle();
            }}
        >
            <span className={shared.labelCheck} aria-hidden>
                {isOn ? <Checkmark /> : <span className={shared.swatch} />}
            </span>
            <span className={shared.labelName}>{label.name}</span>
            {key && <kbd className={shared.labelKey}>{key}</kbd>}
        </button>
    );
};

/** A label a trial carries, where it is read rather than toggled. */
export const LabelTag = ({ label }: { label: Pick<SchemaEvaluationLabel, 'name' | 'color'> }) => (
    <span className={clsx(shared.labelTag, shared[`label_${label.color}`])}>
        <span className={shared.swatch} aria-hidden />
        {label.name}
    </span>
);
