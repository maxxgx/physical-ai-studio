import { SchemaOutcome } from '../../api/openapi-spec';

/** How an outcome reads: green success, amber task failure, red intervention or control fault. */
export type OutcomeTone = 'success' | 'failure' | 'intervention';

export interface OutcomeButton {
    name: string;
    label: string;
    /** The digit that scores it. */
    key: string;
    tone: OutcomeTone;
    success: boolean;
}

/** The booth's bindings: 1 Success … 5 Human touch, and 6 for Wrong object. */
const KNOWN: Record<string, { key: string; tone: OutcomeTone }> = {
    success: { key: '1', tone: 'success' },
    'wrong box': { key: '2', tone: 'failure' },
    dropped: { key: '3', tone: 'failure' },
    timeout: { key: '4', tone: 'failure' },
    'human touch': { key: '5', tone: 'intervention' },
    'wrong object': { key: '6', tone: 'failure' },
};

export const TIMEOUT_OUTCOME = 'timeout';
export const HUMAN_TOUCH_OUTCOME = 'human touch';

const sentenceCase = (name: string) => name.charAt(0).toUpperCase() + name.slice(1);

/** The evaluation's outcomes as buttons, in key order; outcomes the booth did not have take the free digits. */
export const outcomeButtons = (outcomes: SchemaOutcome[]): OutcomeButton[] => {
    const taken = new Set(outcomes.flatMap(({ name }) => (KNOWN[name] ? [KNOWN[name].key] : [])));
    const free = ['1', '2', '3', '4', '5', '6', '7', '8', '9'].filter((digit) => !taken.has(digit));
    return outcomes
        .map(({ name, success = false }) => {
            const known = KNOWN[name];
            return {
                name,
                label: sentenceCase(name),
                key: known?.key ?? free.shift() ?? '',
                tone: known?.tone ?? (success ? 'success' : 'failure'),
                success,
            };
        })
        .toSorted((a, b) => (a.key || 'z').localeCompare(b.key || 'z'));
};

export const outcomeLabel = (name: string | null | undefined) => (name ? sentenceCase(name) : '—');

export const outcomeTone = (outcomes: SchemaOutcome[], name: string | null | undefined): OutcomeTone | null => {
    if (!name) {
        return null;
    }
    return outcomeButtons(outcomes).find((button) => button.name === name)?.tone ?? null;
};
