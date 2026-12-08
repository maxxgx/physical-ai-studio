import { SchemaEvaluation, SchemaEvaluationLabel, SchemaEvaluationTrial } from '../../api/openapi-spec';
import { HOTKEY_ACTIONS, HotkeyActionId } from '../hotkeys/hotkey-actions';
import { formatKeyCombo } from '../hotkeys/key-combo';

export type TrialResult = 'success' | 'fail';

export type LabelColor = SchemaEvaluationLabel['color'];

/** The run screen's palette, in the order new labels take it (as the backend assigns it). */
export const LABEL_COLORS: LabelColor[] = ['blue', 'orange', 'purple', 'teal', 'red', 'green', 'yellow', 'gray'];

/** Every evaluation has this label: the time limit ends a trial as Fail with it. */
export const TIMEOUT_LABEL = 'Timeout';

/**
 * Whether the time limit owns ``label``: only it adds Timeout. The run screen never offers it as a chip, and the
 * editor shows it only to take it off a trial the time limit ended (or put it back there).
 */
export const isTimeoutLabel = (label: Pick<SchemaEvaluationLabel, 'builtin'>) => label.builtin === 'timeout';

/** The labels the run screen offers to tap: every label of the evaluation but Timeout. */
export const tappableLabels = (evaluation: SchemaEvaluation) =>
    evaluation.labels.filter((label) => !isTimeoutLabel(label));

/**
 * The labels the editor offers for ``trial``: Timeout only when the trial carries it or the time limit ended it,
 * so an operator can correct it away (and undo that) but never put it on a Success or an operator's Fail.
 */
export const editableLabels = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial) =>
    evaluation.labels.filter(
        (label) =>
            !isTimeoutLabel(label) || trial.ended_by === 'time_limit' || (trial.label_ids ?? []).includes(label.id)
    );

/** The labels the "Pick and place" preset adds, with their default keys (Timeout is always there). */
export const PICK_AND_PLACE: { name: string; key: string }[] = [
    { name: 'Wrong box', key: 'w' },
    { name: 'Dropped', key: 'x' },
    { name: 'Human touch', key: 'h' },
    { name: 'Wrong object', key: 'o' },
];

/** The keys the backend refuses for a label: they score the trial. */
const RESERVED_LABEL_KEYS = ['S', 'F'];

export const resultLabel = (result: TrialResult | null | undefined) =>
    result === 'success' ? 'Success' : result === 'fail' ? 'Fail' : '—';

/** A label's key as it shows on its chip. */
export const formatLabelKey = (key: string | null | undefined) => (key ? key.toUpperCase() : null);

export const labelsOf = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial): SchemaEvaluationLabel[] => {
    const carried = new Set(trial.label_ids ?? []);
    return evaluation.labels.filter((label) => carried.has(label.id));
};

/** "Fail · Timeout, Slip", for a toast or a saved line. */
export const describeScore = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial) => {
    const names = labelsOf(evaluation, trial).map(({ name }) => name);
    return [resultLabel(trial.result), names.join(', ')].filter(Boolean).join(' · ');
};

/** The next palette colour a new label gets: the least used, the first of those. */
export const nextColor = (used: LabelColor[]): LabelColor =>
    LABEL_COLORS.reduce((best, color) =>
        used.filter((taken) => taken === color).length < used.filter((taken) => taken === best).length ? color : best
    );

/**
 * Why ``key`` cannot toggle a label, or ``null``: one letter or digit, not S or F, not a key another label or a
 * Studio hotkey has (Space, Esc, the recording keys, as the settings bind them).
 */
export const labelKeyProblem = (
    key: string,
    { otherKeys, bindings }: { otherKeys: string[]; bindings: Record<HotkeyActionId, string> }
): string | null => {
    if (key === '') {
        return null;
    }
    if (!/^[a-z0-9]$/i.test(key)) {
        return 'One letter or digit.';
    }
    const upper = key.toUpperCase();
    if (RESERVED_LABEL_KEYS.includes(upper)) {
        return `${upper} scores the trial.`;
    }
    const hotkey = (Object.entries(bindings) as [HotkeyActionId, string][]).find(([, combo]) => combo === upper);
    if (hotkey !== undefined) {
        return `${formatKeyCombo(upper)} is Studio's key for ${HOTKEY_ACTIONS[hotkey[0]].label}.`;
    }
    if (otherKeys.some((other) => other.toUpperCase() === upper)) {
        return `Another label has ${upper}.`;
    }
    return null;
};
