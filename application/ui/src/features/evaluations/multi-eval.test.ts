import { describe, expect, it } from '@rstest/core';

import {
    aggregateItems,
    formatItemFraction,
    isMultiEval,
    multiEvalSummaryLabel,
    trialItemCounts,
    trialItemOutcomes,
    trialTargetCount,
} from './multi-eval';

describe('multi-eval helpers', () => {
    it('resolves fixed, open-ended, and per-scene target counts', () => {
        expect(trialTargetCount(null, 'S1')).toBeNull();
        expect(trialTargetCount({ target_count: 5, scene_counts: {} }, 'S1')).toBe(5);
        expect(trialTargetCount({ target_count: 5, scene_counts: { S2: 8 } }, 'S2')).toBe(8);
        expect(trialTargetCount({ target_count: null, scene_counts: { S2: 4 } }, 'S1')).toBeNull();
        expect(trialTargetCount({ target_count: null, scene_counts: { S2: 4 } }, 'S2')).toBe(4);
    });

    it('pads unlogged items as fail when scored on fixed-target trials, but never while running', () => {
        const cfg = { target_count: 4, scene_counts: {} };
        expect(trialItemOutcomes({ status: 'running', scene_id: 'S1', item_outcomes: ['success'] }, cfg)).toEqual([
            'success',
        ]);
        expect(trialItemOutcomes({ status: 'scored', scene_id: 'S1', item_outcomes: ['success'] }, cfg)).toEqual([
            'success',
            'fail',
            'fail',
            'fail',
        ]);
    });

    it('distinguishes full pass, partial success, and full fail', () => {
        const cfg = { target_count: 3, scene_counts: {} };
        const full = trialItemCounts(
            { status: 'scored', scene_id: 'S1', item_outcomes: ['success', 'success', 'success'] },
            cfg
        );
        expect(full.isFullPass).toBe(true);
        expect(full.isPartial).toBe(false);
        expect(formatItemFraction(full.succeeded, full.total)).toBe('3/3');

        const partial = trialItemCounts(
            { status: 'scored', scene_id: 'S1', item_outcomes: ['success', 'fail', 'fail'] },
            cfg
        );
        expect(partial.isFullPass).toBe(false);
        expect(partial.isPartial).toBe(true);
        expect(partial.rate).toBeCloseTo(1 / 3);

        const zero = trialItemCounts(
            { status: 'scored', scene_id: 'S1', item_outcomes: ['fail', 'fail', 'fail'] },
            cfg
        );
        expect(zero.isFullPass).toBe(false);
        expect(zero.isPartial).toBe(false);
    });

    it('aggregates item completion and full-trial passes across mixed scenes', () => {
        const cfg = { target_count: 3, scene_counts: { S2: 5 } };
        const agg = aggregateItems(
            [
                { status: 'scored', scene_id: 'S1', result: 'fail', item_outcomes: ['success', 'fail'] },
                {
                    status: 'scored',
                    scene_id: 'S2',
                    result: 'success',
                    item_outcomes: ['success', 'success', 'success', 'success', 'success'],
                },
                { status: 'pending', scene_id: 'S1', result: null, item_outcomes: null },
            ],
            cfg
        );
        expect(agg.scoredCount).toBe(2);
        expect(agg.fullPasses).toBe(1);
        expect(agg.succeeded).toBe(6);
        expect(agg.total).toBe(8);
        expect(agg.rate).toBeCloseTo(0.75);
        expect(agg.avgPerTrial).toBeCloseTo(3.0);
    });

    it('formats human-readable multi-eval summary labels', () => {
        expect(isMultiEval({ multi_eval: null })).toBe(false);
        expect(isMultiEval({ multi_eval: { target_count: 5, scene_counts: {} } })).toBe(true);
        expect(multiEvalSummaryLabel(null)).toBe('Standard (Pass/Fail)');
        expect(multiEvalSummaryLabel({ target_count: 5, scene_counts: {} })).toBe('Multi-eval · 5 items/trial');
        expect(multiEvalSummaryLabel({ target_count: null, scene_counts: {} })).toBe('Multi-eval · Open-ended');
    });
});
