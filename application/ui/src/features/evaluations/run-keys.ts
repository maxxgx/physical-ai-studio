/**
 * The run page's keys: fixed in v1 (Settings › Hotkeys has no evaluation keys). A label may take any other letter
 * or digit.
 */
export const RUN_KEYS = {
    start: ' ',
    success: 's',
    fail: 'f',
    stop: 'Escape',
    edit: 'e',
    note: 'n',
    ready: 'r',
    compare: 'c',
} as const;

/** The letters the run page keeps for itself, by what they do (as the backend refuses them for a label). */
export const RESERVED_LABEL_KEYS: Record<string, string> = {
    S: 'Success',
    F: 'Fail',
    E: 'Edit',
    N: 'Note',
    R: 'Scene ready',
    C: 'Compare',
};

export interface LabelLike {
    name: string;
    key?: string | null;
}

/** Why a label's key cannot be used: a run key, or another label's; ``null`` when it is free. */
export const labelKeyClash = (label: LabelLike, others: LabelLike[]): string | null => {
    const key = label.key?.trim().toUpperCase();
    if (!key) {
        return null;
    }
    if (!/^[A-Z0-9]$/.test(key)) {
        return 'One letter or digit';
    }
    if (RESERVED_LABEL_KEYS[key] !== undefined) {
        return `${key} is the ${RESERVED_LABEL_KEYS[key]} key`;
    }
    const other = others.find((candidate) => candidate !== label && candidate.key?.toUpperCase() === key);
    return other ? `${key} is the ${other.name} key` : null;
};

/** Why a label's name cannot be used: empty, Timeout's, or another label's; ``null`` when it is fine. */
export const labelNameClash = (label: LabelLike, others: LabelLike[]): string | null => {
    const name = label.name.trim().toLowerCase();
    if (name === '') {
        return 'Name it';
    }
    if (name === 'timeout') {
        return 'Timeout is added when the time runs out';
    }
    return others.some((candidate) => candidate !== label && candidate.name.trim().toLowerCase() === name)
        ? `${label.name.trim()} is already a label`
        : null;
};
