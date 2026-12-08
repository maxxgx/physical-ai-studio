// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from '@rstest/core';

import { countSwaps, planSchedule } from './schedule';

const letters = (sceneCount: number, modelCount: number, perScene: number, order: 'blocked' | 'abba') =>
    planSchedule(sceneCount, modelCount, perScene, order)
        .map(({ modelIndex }) => 'ABCD'[modelIndex])
        .join('');

describe('planSchedule', () => {
    it('blocks by model within a scene and starts the next scene with the model that ended the last', () => {
        expect(letters(3, 2, 2, 'blocked')).toBe('AABB' + 'BBAA' + 'AABB');
    });

    it('alternates forward and reverse rounds for ABBA', () => {
        expect(letters(1, 2, 4, 'abba')).toBe('ABBAABBA');
        expect(letters(1, 3, 2, 'abba')).toBe('ABCCBA');
    });

    it('indexes the trials in the order they run, with their repeat', () => {
        const plan = planSchedule(2, 2, 1, 'blocked');
        expect(plan.map(({ index }) => index)).toEqual([0, 1, 2, 3]);
        expect(plan.map(({ sceneIndex }) => sceneIndex)).toEqual([0, 0, 1, 1]);
    });

    it('has M × S × R trials', () => {
        expect(planSchedule(15, 3, 1, 'blocked')).toHaveLength(45);
    });
});

describe('countSwaps', () => {
    it('counts model changes between consecutive trials', () => {
        expect(countSwaps(['A', 'A', 'B', 'B', 'B', 'A'])).toBe(2);
        expect(countSwaps([])).toBe(0);
    });

    it('blocked needs fewer swaps than ABBA', () => {
        const swaps = (order: 'blocked' | 'abba') =>
            countSwaps(planSchedule(5, 2, 2, order).map(({ modelIndex }) => modelIndex));
        expect(swaps('blocked')).toBe(5);
        expect(swaps('abba')).toBe(10);
    });
});
