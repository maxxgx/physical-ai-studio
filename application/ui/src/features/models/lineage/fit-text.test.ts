// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from '@rstest/core';

import { estimateWidth, fitText, truncateMiddle } from './fit-text';

describe('fitText', () => {
    it('keeps a name that fits at the first size', () => {
        expect(fitText('sim r17', 152, [17, 14])).toEqual({ text: 'sim r17', fontSize: 17, isCut: false });
    });

    it('shrinks the font a step before it cuts anything', () => {
        // The name the lineage cut to "pi05 r15+r25 (…" while filming.
        expect(fitText('pi05 r15+r25 (s26b)', 152, [17, 14])).toEqual({
            text: 'pi05 r15+r25 (s26b)',
            fontSize: 14,
            isCut: false,
        });
    });

    it('cuts a name too long for the smallest size in the middle, keeping its start and its end', () => {
        const fitted = fitText('bucket v2 ft_r3 + dagger round 2 (SPS final)', 152, [17, 14]);
        expect(fitted.fontSize).toBe(14);
        expect(fitted.isCut).toBe(true);
        expect(fitted.text).toMatch(/^bucket v2.*….*final\)$/);
        expect(estimateWidth(fitted.text, 14)).toBeLessThanOrEqual(152);
    });

    it('measures monospace by characters', () => {
        expect(estimateWidth('abcd', 10, true)).toBeCloseTo(24.8);
        const fitted = fitText('bucket sort sim (model link) and more', 120, [11, 10], true);
        expect(fitted.text).toBe('bucket sor…and more'); // 19 characters of 6.2 px
        expect(estimateWidth(fitted.text, 10, true)).toBeLessThanOrEqual(120);
    });
});

describe('truncateMiddle', () => {
    it('keeps the start a character longer than the end, and gives up at the ellipsis', () => {
        expect(truncateMiddle('abcdefgh', (text) => text.length <= 6)).toBe('abc…gh');
        expect(truncateMiddle('abcdefgh', () => false)).toBe('…');
    });
});
