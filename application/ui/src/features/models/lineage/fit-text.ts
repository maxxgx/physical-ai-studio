/**
 * Fitting a name into a fixed width in the lineage's SVG, where text never wraps or clips by itself.
 *
 * Widths are estimated from the characters (no layout pass, the same in tests and in the browser), a little wide so a
 * name estimated to fit never overflows: first at each font size in turn, then cut in the middle at the smallest, so
 * both the start of a name and its end (a round, a version) stay readable. The full text goes in a tooltip.
 */

const NARROW = new Set([..."iIjl|!.,:;'` "]);
const SEMI = new Set([...'frt()[]{}-/"']);
const WIDE = new Set([...'mwMW@%']);

/** A character's advance in em, for the UI's bold sans: rounded up from Inter ExtraBold (measured 4-12 % under). */
const charEm = (char: string): number => {
    if (NARROW.has(char)) {
        return 0.32;
    }
    if (SEMI.has(char)) {
        return 0.44;
    }
    if (WIDE.has(char)) {
        return 1.04;
    }
    if (char === '…') {
        return 1.1;
    }
    if (char >= 'A' && char <= 'Z') {
        return 0.76;
    }
    return 0.65;
};

/** Monospace fonts advance 0.6 em per character; a little more, to be safe. */
const MONO_EM = 0.62;

export const estimateWidth = (text: string, fontSize: number, mono = false): number =>
    fontSize * (mono ? [...text].length * MONO_EM : [...text].reduce((sum, char) => sum + charEm(char), 0));

/** ``text`` with its middle cut to "…" until ``fits`` holds, keeping the start one character longer than the end. */
export const truncateMiddle = (text: string, fits: (candidate: string) => boolean): string => {
    if (fits(text)) {
        return text;
    }
    const chars = [...text];
    for (let keep = chars.length - 1; keep >= 2; keep--) {
        const head = Math.ceil(keep / 2);
        const candidate = `${chars.slice(0, head).join('').trimEnd()}…${chars
            .slice(chars.length - (keep - head))
            .join('')
            .trimStart()}`;
        if (fits(candidate)) {
            return candidate;
        }
    }
    return '…';
};

export interface FittedText {
    text: string;
    fontSize: number;
    /** Whether ``text`` lost its middle; the full text then goes in a tooltip. */
    isCut: boolean;
}

/** ``text`` at the first of ``sizes`` (largest first) that fits ``maxWidth``, else cut in the middle at the last. */
export const fitText = (text: string, maxWidth: number, sizes: number[], mono = false): FittedText => {
    for (const fontSize of sizes) {
        if (estimateWidth(text, fontSize, mono) <= maxWidth) {
            return { text, fontSize, isCut: false };
        }
    }
    const fontSize = sizes[sizes.length - 1];
    return {
        text: truncateMiddle(text, (candidate) => estimateWidth(candidate, fontSize, mono) <= maxWidth),
        fontSize,
        isCut: true,
    };
};
